# Import relevant libraries and dependencies
import os
import json
import glob
import argparse
from tqdm import tqdm
import pandas as pd

import csv

from datasets import load_metric

from utils.evaluator import TextStyleTransferEvaluator

import numpy as np
import torch
from torch.nn import functional as F
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
# from fairseq.models.roberta import RobertaModel
# from fairseq.data.data_utils import collate_tokens

import math

from transformers import BertTokenizerFast

import datasets

FROM_TO_DICT={
    'positive': 'negative',
    'negative': 'positive',
    'formal': 'informal',
    'informal': 'formal',
    'ungrammatical': 'grammatical',
    'grammatical': 'ungrammatical',
    'Shakespearean': 'modern',
    'modern': 'Shakespearean',
    'oldEnglish': 'modernEnglish',
    'modernEnglish': 'oldEnglish',
    'symbolic': 'English',
    'English': 'symbolic',
}

def label_fn(model, label):
    return model.task.label_dictionary.string(
        [label + model.task.target_dictionary.nspecial]
    )


def compute_sentence_probs(model, tokenizer, preds, device):
    """
        Computes the sentence-level probability of texts in a list.
    """
    probs = []
    for pred in preds:
        sentence = pred
        sent_prob = get_sent_prob(model, tokenizer, sentence, device)
        probs.append(sent_prob)
    return probs


def get_sent_prob(model, tokenizer, text, device):
    """
        Calculates the sentence-level probability.
    """
    with torch.no_grad():
        text_ids = tokenizer.encode(text, return_tensors="pt", truncation=True).to(device)
        if text_ids.shape[1] > 1:
            input_ids = text_ids
            target_ids = text_ids 
            outputs = model(input_ids, labels=target_ids)
            logits = outputs.logits
            probs = F.softmax(logits, dim=2).squeeze()
            sentence_prob = 1.
            
            for i in range(input_ids.shape[1]-1):
                current_probs = probs[i]
                gt_index = input_ids[0][i+1].cpu().item()
                gt_prob = current_probs[gt_index]
                sentence_prob *= gt_prob.cpu().item()
            return sentence_prob
        return 0.


def calc_sentiment_accuracy(model, tokenizer, predictions, target_style, device):
    """
        Given a model, a tokenizer, and a list of predictions, calculates the style-transfer strength (accuracy score) of the list.
    """
    if model is None:
        return None, 0., None
    with torch.no_grad():
        # first negative, second positive
        correcto =  np.zeros(2)
        correct = 0
        probs = []
        pbar = tqdm(predictions, desc='Calculating the style-transfer (sentiment) accuracy...')
        for i, sample in enumerate(pbar):
            # if Amazon or Yelp:
            if tokenizer:
                # If there is a tokenizer, then it means that we are doing sentiment classification and using BERT-classifiers
                input = tokenizer(sample, return_tensors="pt", truncation=True, max_length=512)['input_ids'].to(device)
                pred = model(input)
                positive_prob = torch.softmax(pred['logits'], dim=1)[0][1] # 0-> formal, 1-> informal
                if target_style == 'negative' or target_style == 'formal' or target_style == 'modern':
                    probs.append(1. - positive_prob.cpu())
                    if (1. - positive_prob) > 0.5:
                        correcto[0] += 1
                        correct += 1
                else:
                    probs.append(positive_prob.cpu())
                    if positive_prob > 0.5:
                        correcto[1] += 1
                        correct += 1
            else:
                # This means that we are using the Shakespeare classifier from https://drive.google.com/drive/folders/1XRVeNjxlXojEAzJOOyHVPg0z_9VyIpmo
                samples = [sample]

                inputs = [model.bpe.encode(sample) for sample in samples]
                input_batch = collate_tokens([model.task.source_dictionary.encode_line("<s> " + input + " </s>", append_eos=False) for input in inputs], pad_idx=1)
                input_batch = input_batch[:, : 512]

                with torch.no_grad():
                    preds = model.predict('sentence_classification_head', input_batch.long())
                pred_labels_label = [label_fn(model, x.argmax(axis=0).item()) for x in preds]
                if target_style == 'modern':
                    if pred_labels_label[0] == 'modern':
                        correcto[0] += 1
                        correct += 1
                else:
                    if pred_labels_label[0] == 'original':
                        correcto[1] += 1
                        correct += 1
        return correcto/float(len(predictions)), correct/float(len(predictions)), probs


def calc_blue(metric, predictions, references, lowercaseBool=True):
    """
        Given predictions and references, calculates the BLEU or sacreBLEU score.
    """
    results = metric.compute(predictions=predictions, references=references, lowercase=lowercaseBool) #, lowercase=lowercaseBool) #lowercase=lowercaseBool
    return results


def calc_perplexity_sent_average(model, tokenizer, predictions, device):
    """
        Calculates the sentence-level perplexity.
    """
    with torch.no_grad():
        ppls = []
        error_s = 0
        pbar = tqdm(predictions, desc='Calculating the sentence-level perplexity scores...')
        for i, sample in enumerate(pbar):
            tokens_tensor = tokenizer.encode(sample, return_tensors="pt", truncation=True, max_length=512).to(device)
            if tokens_tensor.shape[1] > 1:
                loss = model(tokens_tensor, labels=tokens_tensor)[0]
                ppl = np.exp(loss.cpu().detach().numpy())
                if math.isnan(ppl):
                    error_s += 1
                else:
                    ppls.append(ppl)
    return sum(ppls)/len(ppls), error_s

# Reference: https://github.com/shentianxiao/language-style-transfer/blob/f078a9d342705ea62b04dd3ac5926d3467c2ac63/code/language_model.py#L102
def calc_perplexity_token_average(model, tokenizer, predictions, device):
    """
        Calculates the token-level perplexity.
    """
    with torch.no_grad():
        nlls = []
        total = 0
        error_s = 0
        pbar = tqdm(predictions, desc='Calculating the token-level perplexity scores...')
        for i, sample in enumerate(pbar):
            text_ids = tokenizer.encode(sample, return_tensors="pt", truncation=True, max_length=512).to(device)
            if text_ids.shape[1] > 1:
                input_ids = text_ids[:, :-1]
                target_ids = text_ids[:, 1:]
                outputs = model(input_ids)
                preds = outputs.logits[0]
                calc_loss = F.nll_loss(F.log_softmax(preds, dim=1), target_ids[0])
                neg_log_likelihood = calc_loss * input_ids.shape[1]
                total += input_ids.shape[1]
                nlls.append(neg_log_likelihood)
            else:
                error_s += 1
        ppl = torch.exp(torch.stack(nlls).sum() / total)
        return ppl.item(), error_s


def all_references_in_one(ref_list):
    num_refences = len(ref_list)
    num_sentences = len(ref_list[0])
    references = []
    for i in range(num_sentences):
        arr = []
        for j in range(num_refences):
            arr.append(ref_list[j][i][0])
        references.append(arr)
    return references


def set_format(metric_name, dataset_type, exs):
    arr = None
    if metric_name == 'bleu':
        if dataset_type == 'ground_truth':
            arr = [[(ex.strip()).split(' ')] for ex in exs]
        else:
            arr = [(ex.strip()).split(' ') for ex in exs]
    else:
        if dataset_type == 'ground_truth':
            arr = [[ex.strip()] for ex in exs]
        else:
            arr = [ex.strip() for ex in exs]
    return arr

# evaluate style strength ('oracle' classifier)
def choose_best_output_from_oracle(model, tokenizer, preds, target_style, device):
    with torch.no_grad():
        probs = []
        for sample in preds:            
            # If there is a tokenizer, then it means that we are doing sentiment classification and using BERT-classifiers
            input = tokenizer.encode(sample, return_tensors="pt", truncation=True, max_length=512).to(device)
            pred = model(input)
            positive_prob = torch.softmax(pred['logits'], dim=1)[0][1]
            target_prob = positive_prob.cpu().item()
            if target_style == 'negative':
                target_prob = 1. - target_prob
            probs.append(target_prob)
        return None, None, probs


# evaluate style strength (mlm)
def choose_best_output_from_mlm(model, tokenizer, preds, target_style, device):
    with torch.no_grad():
        orig_style = FROM_TO_DICT[target_style]

        orig_style_token = tokenizer.encode_plus(orig_style)['input_ids'][1]
        target_style_token = tokenizer.encode_plus(target_style)['input_ids'][1]

        probs = []
        for pred in preds:
            sentence = pred
            text = f'The following text is {tokenizer.decode(tokenizer.mask_token_id)}: {sentence}'
            input = tokenizer(text, return_tensors='pt', truncation=True, max_length=128).to(device)
            mask_index = torch.where(input["input_ids"][0] == tokenizer.mask_token_id)
            masked_output = model(**input)
            logits = masked_output.logits
            softmax = F.softmax(logits, dim = -1)
            mask_word = softmax[0, mask_index, :]
            full_probability = mask_word[0]
            orig_style_prob = full_probability[orig_style_token]
            target_style_prob = full_probability[target_style_token]
            normalized_prob = target_style_prob / (orig_style_prob  + target_style_prob)
            probs.append(normalized_prob.cpu())
        return None, None, probs


def rerank(preds, prompt, ignore_fluency, bertscore, oracle, model, tokenizer, ppl_model, ppl_tokenizer, target_style, device):
    if len(preds) == 1:
        return preds[0]

    # Similarity score
    references = [prompt] * len(preds)

    results = bertscore.compute(predictions=preds, references=references, lang='en')
    similarity_scores = [v for v in results["f1"]]

    # Sentiment/Style-Transfer (accuracy) score
    if oracle:
        _, _, sentiment_scores = choose_best_output_from_oracle(model, tokenizer, preds, target_style, device)
    else:
        _, _, sentiment_scores = choose_best_output_from_mlm(model, tokenizer, preds, target_style, device)

    total_probs = np.array(similarity_scores) * np.array(sentiment_scores) 
    
    # Fluency score
    if not ignore_fluency:
        fluency_scores = compute_sentence_probs(ppl_model, ppl_tokenizer, preds, device)
        total_probs *= np.array(fluency_scores)
    
    max_index = np.argmax(total_probs)
    return preds[max_index]

def read_references(references_path_dir, metric):
    references_paths = glob.glob(references_path_dir,recursive=True)
    references_paths.sort()

    print(references_paths)
    references_arr = []
    for ref_path in references_paths:
        with open(ref_path, 'r', encoding='utf-8') as f:
            ref = f.readlines()
        ref = set_format(metric, 'ground_truth', ref)
        references_arr.append(ref)
    references = all_references_in_one(references_arr)
    return references

def read_predictions(prediction_path, metric):
    with open(prediction_path, 'r', encoding='utf-8') as f:
        jsonl_list = list(f)
        generated_output_list = []
        for jsonl_line in jsonl_list:
            generated_output_list.append(json.loads(jsonl_line)['generated_output'])
    # TODO: 考虑rerank
    # def rerank(generated output)
    return generated_output_list

def read_predictions_per_prompt(prediction_path):
    '''Read predictions every prompt from xxx.jsonl. Note, only for 1 sample
    '''
    if 'jsonl' in prediction_path:
        with open(prediction_path, 'r', encoding='utf-8') as f:
            json_list = list(f)
            output_list = []
            for _ in range(len(json.loads(json_list[0])['generated_output'])):
                output_list.append([])
            for jsonl_line in json_list:
                jsonl_line = json.loads(jsonl_line)
                
                for i, output in enumerate(jsonl_line['generated_output']):
                    assert len(output) == 1, "'read_predictions_per_prompt' only for 1 sample"
                    output_list[i].append(output[0])
    return output_list

def main():
    # Parser arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--ppl_model', default='models/pretrained_lms/gpt2_large')
    parser.add_argument('--classifier', default='models/evaluate_classifier/shakespearev2_clean')
    parser.add_argument('--classifier_tokenizer', default='models/pretrained_lms/roberta-large')
    
    parser.add_argument('--metric', type=str, default='sacrebleu', choices=['bleu', 'sacrebleu'])
    
    parser.add_argument('--case_sensitive', action='store_true')
    
    parser.add_argument('--src_style', type=str, default='modern')
    parser.add_argument('--tgt_style', type=str, default='Shakespearean')

    parser.add_argument('--ref_dataset', type=str, default='shakespearev2_clean')
    parser.add_argument('--output_path', type=str, default='outputs/shakespearev2_clean/gpt2-xl/4_shot_3_samples/fixed/modern_text-label-pairs_ignore-fluency')
    parser.add_argument('--results_save_path', type=str, default=f'results/test_lowercase.tsv')

    parser.add_argument('--target_label', type=int)

    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载classifier
    tokenizer_name = args.classifier_tokenizer
    classifier_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Reset the output file
    print(f'*** Results will save at: {args.results_save_path}')
    results_save_path = args.results_save_path
    os.makedirs(os.path.dirname(results_save_path), exist_ok=True)
    with open(results_save_path, 'w') as f:
        pass

    # Case sensitive (lowercase or not?)
    case_sensitive = not args.case_sensitive

    # style
    src_style = args.src_style
    tgt_style = args.tgt_style

    ref_dataset = args.ref_dataset

    # 加载evaluator
    evaluator = TextStyleTransferEvaluator(
        style_classifier=args.classifier,
        style_tokenizer=classifier_tokenizer,
        ppl_lm=args.ppl_model,
        lower_outputs=case_sensitive,
    )

    # Read references
    ### Outputs
    output_references_path_dir = f'archive/dataset/{ref_dataset}/gt_{src_style}_output*.txt'
    output_references = read_references(output_references_path_dir, args.metric)

    ### Inputs
    input_references_path = f'archive/dataset/{ref_dataset}/gt_{src_style}_input.txt'
    input_references = read_references(input_references_path, args.metric)
    

    # target labels
    target_labels = [f'LABEL_{args.target_label}'] * len(input_references)

    # Prediction output directory
    output_path = args.output_path
    # Run 
    results_tsv = {}
    print(output_path)

    if 'jsonl' in output_path:
        predictions = read_predictions_per_prompt(prediction_path=output_path)
    else:
        predictions = read_predictions(output_path, args.metric) # (data_len, )
        
    content, style, fluency, joint_score, gm, bleu, bert_score, ppl = evaluator.evaluate_output(
        source_texts=input_references,
        output_texts=predictions,
        target_labels=target_labels,
        ref_texts=output_references
    )
    results_tsv[src_style + '-Self-BertScore'] = content
    results_tsv[src_style + '-Style'] = style
    results_tsv[src_style + '-Fluency'] = fluency
    results_tsv[src_style + '-Joint-Score'] = joint_score
    results_tsv[src_style + '-GM'] = gm
    results_tsv[src_style + '-Ref-SBLEU'] = bleu
    results_tsv[src_style + '-Ref-BertScore'] = bert_score
    results_tsv[src_style + '-PPL'] = ppl
    print(f'... Content: {content} ; Style: {style}; Fluency: {fluency}; Joint-Score: {joint_score}')

    results_df = pd.DataFrame(
        results_tsv,
        index=[0]
    )
    results_df.to_csv(results_save_path, index=False)

    with open(os.path.join(os.path.dirname(results_save_path), 'text_label_pairs'), 'w', encoding='utf-8') as f:
        for input, pre in zip(input_references, predictions):
            line = json.dumps(
                {
                    "text": input[0],
                    "generated_output": [pre]
                }
            )
            print(line, file=f)

    # print(predictions[:3])
    # exit()
    
if __name__ == "__main__":
    main()