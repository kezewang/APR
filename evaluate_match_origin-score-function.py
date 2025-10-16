# Import relevant libraries and dependencies
import os
import json
import glob
import argparse
from tqdm import tqdm
import pandas as pd
from datasets import load_metric
from bert_score import BERTScorer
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
from warnings import warn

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
        # pbar = tqdm(predictions, desc='Calculating the style-transfer (sentiment) accuracy...')
        for i, sample in enumerate(predictions):
            # if Amazon or Yelp:
            if tokenizer:
                # If there is a tokenizer, then it means that we are doing sentiment classification and using BERT-classifiers
                input = tokenizer.encode(sample, return_tensors="pt", truncation=True, max_length=512).to(device)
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
    # results = metric.compute(predictions=predictions, references=references) #lowercase=lowercaseBool
    results = metric.compute(predictions=predictions, references=references, lowercase=lowercaseBool) #lowercase=lowercaseBool
    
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
            if target_style == 'negative' or target_style == 'formal' or target_style == 'modern':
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

def rerank_predictions(output_path, metric, oracle, classifier, cls_tokenizer, tgt_style, device,):
    '''Rerank sampled predictions.
    Args:
        output_path (`str`): path of LLM `predictions`.
        
        `predicitons` is a file of lines of `prediction` conditioned on one prompt.
        - `prediction` (`Dict`): {'text': str, 'generated_output': list of list of str}
    '''
    with open(output_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        pdar = tqdm(lines, desc='Choosing best prompt prediction by oracle...', total=len(lines))
        best_generated_outputs = []
        for line in pdar:
            line = json.loads(line)
            text = line['text']
            generated_outputs = line['generated_output'] # list of list of strs
            if isinstance(generated_outputs[0], str):
                generated_outputs = [generated_outputs]
            max_in_prompt_score = -1.
            best_generated_output = None
            for outputs in generated_outputs:
                for output in outputs:
                    # import pdb
                    # pdb.set_trace()
                    # results = metric.compute(predictions=[output], references=[[text]], lang='en')
                    # similarity_scores = [v for v in results["f1"]]

                    new_bertscore = metric.score([output], [[text]])[2]
                    similarity_scores = [max(s, 0) for s in new_bertscore.tolist()]
            



                    if oracle:
                        _, _, sentiment_scores = choose_best_output_from_oracle(classifier, cls_tokenizer, [output], tgt_style, device)
                    else:
                        _, _, sentiment_scores = choose_best_output_from_mlm(classifier, cls_tokenizer, [output], tgt_style, device)

                    # in_prompt_score = np.array(similarity_scores) * np.array(sentiment_scores)
                    in_prompt_score = (np.array(similarity_scores) + np.array(sentiment_scores)) / 2
                    warn("You choose best by 'rlprompt score function'")
                    if in_prompt_score > max_in_prompt_score:
                        max_in_prompt_score = in_prompt_score
                        best_generated_output = output
            # best_generated_output = generated_outputs[0][0]
            best_generated_outputs.append(best_generated_output)
        return best_generated_outputs
            
            

def main():
    # Parser arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--ppl_model', default='models/pretrained_lms/gpt2_large')
    parser.add_argument('--few_shot_classifier', type=str)
    parser.add_argument('--classifier', type=str)
    parser.add_argument('--classifier_tokenizer', default='models/pretrained_lms/roberta-large')
    
    parser.add_argument('--metric', type=str, default='sacrebleu', choices=['bleu', 'sacrebleu'])
    parser.add_argument('--few_shot_metric', type=str, choices=['bleu', 'sacrebleu', 'bertscore'])

    parser.add_argument('--few_shot_cls_metric_name', type=str)

    parser.add_argument('--case_sensitive', action='store_true')
    
    parser.add_argument('--src_style', type=str, default='negative')
    parser.add_argument('--tgt_style', type=str, default='positive')

    parser.add_argument('--ref_dataset', type=str, default='yelp_clean')
    parser.add_argument('--n_prompts_output_path', type=str, default='models/prompt_match/yelp_train_clean_train_v3_start-idx-0_end-idx-20000/textcnn/negative/interaction_sep_regression_point_wise_from_scratch/lr-0.0001_bs-16_epoch-100/0_shot_1_samples/matched-top-3_random-top-3/gpt2-xl_negative.jsonl')
    parser.add_argument('--results_save_path', type=str, default=f'results/yelp_clean/train_V3_random3_test.tsv')

    parser.add_argument('--output_references_file', type=str, default=None)
    parser.add_argument('--input_references_file', type=str, default=None)

    parser.add_argument('--target_label', type=int)

    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载classifier
    model_name = args.classifier
    tokenizer_name = args.classifier_tokenizer
    # print('*** Loading the classifier...')
    if '_train' in model_name:
        model_name = model_name.replace('_train', '')
    # classifier = AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
    classifier_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    # print(f'Loaded classifier. Parameters: {sum(p.numel() for p in classifier.parameters()):_}')

    few_shot_cls_metric_name = args.few_shot_cls_metric_name
    if few_shot_cls_metric_name == 'oracle':
        oracle = True
    elif few_shot_cls_metric_name == 'mlm':
        oracle = False
    else:
        raise ValueError("'few_shot_cls_metric_name' should be 'oracle' or 'mlm'" )
    
    if oracle :
        print('*** Loading the oracle style classifier...')
        few_shot_classifier = AutoModelForSequenceClassification.from_pretrained(args.few_shot_classifier).eval().to(device)
    else:
        print('*** Loading the MLM style classifier...')
        few_shot_classifier = AutoModelForMaskedLM.from_pretrained(args.few_shot_classifier).eval().to(device)

    print(f'Loaded rerank classifier. Parameters: {sum(p.numel() for p in few_shot_classifier.parameters()):_}')
    
    # Reset the output file
    print(f'*** Results will save at: {args.results_save_path}')
    results_save_path = args.results_save_path
    os.makedirs(os.path.dirname(results_save_path), exist_ok=True)
    with open(results_save_path, 'w') as f:
        pass

    # Few Shot Rerank Metric: BLEU or SacreBLEU or BertScore
    if args.few_shot_metric == 'bleu':
        few_shot_metric = load_metric("bleu")
    elif args.few_shot_metric == 'sacrebleu':
        few_shot_metric = load_metric("sacrebleu") # preferred xmetric
    else:
        few_shot_metric = BERTScorer('roberta-large',
                                device=0,
                                # rescale_with_baseline=True,
                                lang='en')
        warn('you ignore bertscore rescale.')
        
    # Case sensitive (lowercase or not?)
    case_sensitive = not args.case_sensitive

    # style
    src_style = args.src_style
    tgt_style = args.tgt_style

    ref_dataset = args.ref_dataset
    style = src_style

    # 加载evaluator
    evaluator = TextStyleTransferEvaluator(
        style_classifier=args.classifier,
        style_tokenizer=classifier_tokenizer,
        ppl_lm=args.ppl_model,
        lower_outputs=case_sensitive,
    )

    # Read references
    ### Outputs
    if args.output_references_file is None:
        output_references_path = f'archive/dataset/{ref_dataset}/gt_{src_style}_output*.txt'
    else:
        output_references_path = os.path.join(f'archive/dataset/{ref_dataset}',args.output_references_file)
    output_references = read_references(output_references_path, args.metric)

    ### Inputs
    if args.input_references_file is None:
        input_references_path = f'archive/dataset/{ref_dataset}/gt_{src_style}_input.txt'
    else:
        input_references_path = os.path.join(f'archive/dataset/{ref_dataset}',args.input_references_file)
    input_references = read_references(input_references_path, args.metric)

    # target labels
    target_labels = [f'LABEL_{args.target_label}'] * len(input_references)

    # Prediction output directory
    n_prompts_output_path = args.n_prompts_output_path
    
    # Run 
    results_tsv = {}
    print(n_prompts_output_path)

    predictions = rerank_predictions(
        output_path=n_prompts_output_path,
        oracle=oracle,
        metric=few_shot_metric,
        classifier=few_shot_classifier,
        cls_tokenizer=classifier_tokenizer,
        tgt_style=tgt_style,
        device=device,
    )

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
    seed = int(n_prompts_output_path.split('/')[-1].split('_')[-1].split('.')[0].split('-')[-1])
    if seed == 100 or seed==42 or seed==1029:
        warn(f'You take seed {seed} from {n_prompts_output_path}. Check if it IS expected.')
        file_name = f'{args.src_style}_text_label_pairs_{seed}'
    else:
        file_name = f'{args.src_style}_text_label_pairs'
    with open(os.path.join(os.path.dirname(results_save_path), file_name), 'w', encoding='utf-8') as f:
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