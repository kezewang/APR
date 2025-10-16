# Import relevant libraries and dependencies
import os
import json
import glob
import argparse
from tqdm import tqdm        
from warnings import warn

import csv

from datasets import load_metric
from bert_score import BERTScorer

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

'''
1. label
2. 
'''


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
            if target_style in ['negative', 'formal', 'modern']:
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
            input = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(device)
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

def rank_score(preds, reference, ignore_fluency, ignore_style, ignore_similarity, sum_rank, sim_weight, similarity_metric, sim_metric_name, cls_metric_name, \
               style_strength_model, style_strength_tokenizer, ppl_model, ppl_tokenizer, target_style, device, ):
    '''Rank prompt for each input by score.
    args:
        preds: list of str. LLM predictions of each prompt of input text.
        reference: str. input text string.
        sum_rank: bool. whether scored by sum of evaluation dimension.
        sim_weight: float. if 'sum_rank' is true, weight of similiary measurement.
        
        
        target_style: str. Target style.
        device: torch.device.
    '''
    # Similarity score ('bertscore' or 'scarebleu')
    if not ignore_similarity:
        if sim_metric_name == 'bertscore':
            references = [reference] * len(preds)
            new_bertscore = similarity_metric.score(preds, references)[2]
            similarity_scores = [max(s, 0) for s in new_bertscore.tolist()]

            # similarity_scores = new_bertscore.tolist()

            # results = similarity_metric.compute(predictions=preds, references=references, lang='en') # 注意这里是和prompt计算
            # similarity_scores = [v for v in results["f1"]]

        if sim_metric_name == 'sacrebleu':
            similarity_scores = []
            for pred in preds:
                similarity_scores.append(similarity_metric.compute(predictions=[pred], references=[[reference]], lowercase=True)['score']/100.) # 注意这里是和prompt计算
    else:
        similarity_scores = np.array([1.] * len(preds))

    # Style-Transfer (accuracy) score by MLM
    if not ignore_style:
        if cls_metric_name == 'oracle':
            _, _, sentiment_scores = choose_best_output_from_oracle(style_strength_model, style_strength_tokenizer, preds, target_style, device)
        if cls_metric_name == 'mlm':
            _, _, sentiment_scores = choose_best_output_from_mlm(style_strength_model, style_strength_tokenizer, preds, target_style, device)
    else:
        sentiment_scores = np.array([1.] * len(preds))
    
    # Fluency score
    if not ignore_fluency:
        fluency_scores = compute_sentence_probs(ppl_model, ppl_tokenizer, preds, device)
    else:
        fluency_scores = np.array([1.] * len(preds))

    if sum_rank and ignore_fluency:
 
        total_probs = (1-sim_weight) * np.array(sentiment_scores) + sim_weight * np.array(similarity_scores)
        # print(f'sentiment scores: {sentiment_scores}')
        # print(f'similarity scores: {similarity_scores}')
        # print(f'total propbs: {total_probs}')
        # exit()
    else:
        # total_probs = np.array(similarity_scores) * np.array(sentiment_scores) * np.array(fluency_scores)

        similarity_scores_np = np.array(similarity_scores)
        total_probs = (similarity_scores_np + np.array(sentiment_scores)) / 2
        # total_probs = (np.array(similarity_scores) + np.array(sentiment_scores)) / 2
    # print('preds: ', preds)
    # print('refs:    ', reference)
    # print('sent:    ', sentiment_scores)
    # print('sim: ', similarity_scores)
    # exit()
    # Max
    index = np.argmax(total_probs)
    score = np.max(total_probs) # 取max
    # score = np.average(total_probs) # 取avg
    return score, index

def main():
    # Parser arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--case_sensitive', action='store_true')
    parser.add_argument('--cls_metric_name', type=str, default='mlm', help="'oracle' style classifier or 'mlm' classifier")
    parser.add_argument('--sim_metric_name', type=str, default='bertscore', help="Cacualte similarity score between 'inputs' and 'predictions' by 'bertscore' or 'sacrebleu'")
    
    parser.add_argument('--output_path', type=str, default='outputs/yelp_clean/gpt2-xl/4_shot_3_samples/auto/gpt2-xl_positive_curly_bracket.jsonl')
    parser.add_argument('--results_save_dir', type=str, default='outputs/yelp_clean/gpt2-xl/4_shot_3_samples/auto')
    
    parser.add_argument('--src_style', type=str, default='positive')
    parser.add_argument('--tgt_style', type=str, default='negative')
    
    parser.add_argument('--ignore_fluency', type=bool, default=False)
    parser.add_argument('--ignore_style', type=bool, default=False)
    parser.add_argument('--ignore_similarity', type=bool, default=False)
    
    parser.add_argument('--normalization', type=bool, default=False)

    parser.add_argument('--ppl_model', default='models/pretrained_lms/gpt2_large')
    parser.add_argument('--classifier_path', default='models/pretrained_lms/roberta-large/')

    parser.add_argument('--all_scores', type=bool, default=False)
    parser.add_argument('--start_idx', type=str, default=None)
    parser.add_argument('--end_idx', type=str, default=None)
    parser.add_argument('--sum_rank', type=bool, default=False)
    parser.add_argument('--similarity_weight', type=float, default=None)
    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # similarity metric
    sim_metric_name = args.sim_metric_name
    if sim_metric_name == 'bertscore':
        print('*** Loading the BERTScore model...')
        # similarity_metric = load_metric("bertscore")
        similarity_metric=BERTScorer('roberta-large',
                                      device=0,
                                      rescale_with_baseline=True,
                                      lang='en')
        warn('you ignore rescale of BERT-score.')
    elif sim_metric_name == 'sacrebleu':
        print('*** Loading the SacreBLEU...')
        similarity_metric = load_metric("sacrebleu")
    else:
        print('Value error in  "sim_metric_name"')
        exit()

    # Style strength model
    cls_metric_name = args.cls_metric_name
    if cls_metric_name == 'oracle':
        print('*** Loading the oracle style classifier...')
        style_strength_model = AutoModelForSequenceClassification.from_pretrained(args.classifier_path).eval().to(device)
        style_strength_tokenizer = AutoTokenizer.from_pretrained(args.classifier_path)
    elif cls_metric_name == 'mlm':
        print('*** Loading the MLM style classifier...')
        style_strength_model = AutoModelForMaskedLM.from_pretrained(args.classifier_path).eval().to(device)
        style_strength_tokenizer = AutoTokenizer.from_pretrained(args.classifier_path)
    else:
        print("Value error in 'cls_metric_name'")
        exit()

    print(f'Loaded model. Parameters: {sum(p.numel() for p in style_strength_model.parameters()):_}')

    # Fluency model -- fluency is measured in terms of perplexity
    print(f'*** Loading the PPL model ({args.ppl_model})...')
    ppl_model = AutoModelForCausalLM.from_pretrained(args.ppl_model).eval().to(device)
    ppl_tokenizer = AutoTokenizer.from_pretrained(args.ppl_model)
    
    output_path = args.output_path
    src_style = args.src_style
    tgt_style = args.tgt_style
    results_save_dir = args.results_save_dir
    if not os.path.exists(results_save_dir):
        os.makedirs(results_save_dir)

    # results path 
    results_save_path = os.path.join(results_save_dir, f'{src_style}_text-label-pairs')
    if args.ignore_fluency == True:
        print("*** Rank ignore fluency")
        results_save_path += "_ignore-fluency" # 
        # print("*** Debug !!!")
    if args.ignore_style == True:
        print("*** Rank ignore style")
        results_save_path += "_ignore-style"
    if args.ignore_similarity == True:
        print("*** Rank ignore similarity")
        results_save_path += "_ignore-similarity"
    assert (not (args.ignore_fluency  and args.ignore_style and args.ignore_similarity)), "You can't ignore everything!"

    if args.all_scores:
        print('*** All scores')
        results_save_path += '_all-scores'
    if args.start_idx is not None and args.end_idx is not None:
        print(f'*** Start and End index: {args.start_idx}, {args.end_idx}')
        results_save_path += f'_start-idx-{args.start_idx}_end-idx-{args.end_idx}'

    if args.sum_rank and args.ignore_fluency:
        assert args.similarity_weight is not None, 'You should set similarity weight, when you using \'sum_rank\''
        print(f'*** Ranked by sumed scores. Similarity weight is {args.similarity_weight}')
        results_save_path += f"_sum-rank_sim-weight-{args.similarity_weight}"

    # Initialize empty file
    with open(results_save_path, 'w', encoding='utf-8') as writer:
        pass
    print(output_path)
    with open(output_path, 'r', encoding='utf-8') as f:
        '''
        input   --->    prompt1 --->    [pred11, pred12]
                --->    prompt2 --->    [pred21, pred22]
        '''
        with open(results_save_path, 'a', encoding='utf-8') as writer:
            pbar = tqdm(list(f), desc='Computing rank scores')
            for line in pbar:
                line = json.loads(line)
                text = line['text']
                list_preds = line['generated_output']
                labels = line['labels']
                prompts_score = []
                prompts_preds_idx = []
                for preds, label in zip(list_preds, labels):
                    # 注意：
                    # 1. rank_score 和 prompt 一一对应； 
                    # 2. rank_score 取的是 max(k_samples)
                    # import pdb
                    # pdb.set_trace()
                    score, sample_idx = rank_score(
                        preds=preds,
                        reference=text,
                        ignore_fluency=args.ignore_fluency,
                        ignore_style=args.ignore_style,
                        ignore_similarity=args.ignore_similarity,
                        similarity_metric=similarity_metric,
                        sim_metric_name=sim_metric_name,
                        cls_metric_name=cls_metric_name,
                        style_strength_model=style_strength_model,
                        style_strength_tokenizer=style_strength_tokenizer,
                        ppl_model=ppl_model,
                        ppl_tokenizer=ppl_tokenizer,
                        target_style=tgt_style,
                        sum_rank=args.sum_rank,
                        sim_weight=args.similarity_weight,
                        device=device
                    )
                    prompts_score.append(score)
                    prompts_preds_idx.append(sample_idx)
                # import pdb
                # pdb.set_trace()
                # with open('score.txt', 'w', encoding='utf-8') as f:
                    
                max_index = np.argmax(prompts_score)
                label = labels[max_index]
                max_sample_idx = prompts_preds_idx[max_index]
                if args.all_scores:
                    generated_output = []
                    for idx, preds in zip(prompts_preds_idx, list_preds):
                        generated_output.append(preds[idx])
                    print(
                        json.dumps({'text': text, 'tgt_style': tgt_style, 'label': label, 'labels': labels, 'scores': prompts_score, 'generated_output': generated_output}),
                        file=writer
                )   
                else: 
                    print(
                        json.dumps({'text': text, 'tgt_style': tgt_style, 'label': label, 'generated_output': list_preds[max_index][max_sample_idx]}),
                        file=writer
                    )

class Score():
    def __init__(self,
                 src_style,
                 tgt_style,
                 sim_metric_name, # 'sacrebleu' / 'bertscore'
                 cls_metric_name, # 'oracle' / 'mlm'
                 style_strength_model_path,
                 style_strength_tokenizer_path,
                 ppl_model_path,
                 ppl_tokenizer_path,
                 device) -> None:
            # styles
            self.src_style = src_style
            self.tgt_style = tgt_style

            # device
            self.device = device

            # similarity model
            self.sim_metric_name = sim_metric_name
            self.sim_model = self.load_similarity_model(sim_metric_name)

            # Style strength model
            self.cls_metric_name = cls_metric_name
            self.cls_model, self.cls_tokenizer = self.load_style_strength_model(
                cls_metric_name=cls_metric_name,
                style_strength_model_path=style_strength_model_path,
                style_strength_tokenizer_path=style_strength_tokenizer_path
            )

            # PPL model
            self.ppl_model, self.ppl_tokenizer = self.load_ppl_model(
                ppl_model_path=ppl_model_path,
                ppl_tokenizer_path=ppl_tokenizer_path
            )

    def load_style_strength_model(self, cls_metric_name, style_strength_model_path, style_strength_tokenizer_path):
        '''Load style strength classify model
        args:
            cls_metric_name: str. Measurement method of 'style strength'. Choosing from 'oracle' / 'mlm'.
            style_strength_model_path: str. Model path of style strength classify model.
            style_strength_tokenizer_path: str. Tokenizer path of style strength classify model.
        returns:
            model: transformers.Pretrained_model.
            tokenizer: transformers.Tokenizer.
        '''
        if cls_metric_name == 'oracle':
            print('*** Loading the oracle style classifier...')
            model = AutoModelForSequenceClassification.from_pretrained(style_strength_model_path).eval().to(self.device)
        elif cls_metric_name == 'mlm':
            print('*** Loading the MLM style classifier...')
            model = AutoModelForMaskedLM.from_pretrained(style_strength_tokenizer_path).eval().to(self.device)
        else:
            raise ValueError("Value error in 'cls_metric_name'")
        
        tokenizer = AutoTokenizer.from_pretrained(style_strength_tokenizer_path)

        return model, tokenizer

    def load_ppl_model(self, ppl_model_path, ppl_tokenizer_path):
        '''Load ppl model
        args:
            ppl_model: transformers.Pretrained_model.
            ppl_tokenizer: transformers.Tokenizer.
        '''
        model = AutoModelForCausalLM.from_pretrained(ppl_model_path).eval().to(self.device)
        tokenizer = AutoTokenizer.from_pretrained(ppl_tokenizer_path)
        return model, tokenizer 
    
    def load_similarity_model(self, sim_metric_name):
        '''Load similarity model
        args:
            similarity_metric: str. measurement method of 'similarity'. Choosing from 'bertscore' / 'sacrebleu'.
        '''
        if sim_metric_name == 'bertscore':
            print('*** Loading the BERTScore model...')
            similarity_metric = load_metric("bertscore")
        elif sim_metric_name == 'sacrebleu':
            print('*** Loading the SacreBLEU...')
            similarity_metric = load_metric("sacrebleu")
        else:
            raise ValueError('Value error in  "sim_metric_name"')
            exit()
        return similarity_metric
    
    def rank_score(self,
                   preds,
                   reference,
                   ignore_similarity=False,
                   ignore_style=False,
                   ignore_fluency=True,
                   sum_rank=False,
                   sim_weight=0.5):
        '''Rank prompt for each input by score.
        args:
            preds: list of str. LLM predictions of each prompt of input text.
            reference: str. input text string. 
            ignore_fluency: bool. Whether consider 'fluency' of predicitons when caculate score for each prompt of input.
            ignore_style: bool. Whether consider 'style strength' of predicitons when caculate score for each prompt of input.
            ignore_similarity: bool. Whether consider 'similarity' between predictions and input.
            sum_rank: bool. whether scored by sum of evaluation dimension.
            sim_weight: float. if 'sum_rank' is true, weight of similiary measurement.
        '''
        # Similarity score
        if not ignore_similarity:
            if self.sim_metric_name == 'bertscore':
                references = [reference] * len(preds)
                results = self.sim_model.compute(predictions=preds, references=references, lang='en')
                similarity_scores = [v for v in results["f1"]]
            if self.sim_metric_name == 'sacrebleu':
                similarity_scores = []
                for pred in preds:
                    similarity_scores.append(self.sim_model.compute(predictions=[pred], references=[[reference]])['score']/100.)
            similarity_scores = np.array(similarity_scores)
        else:
            similarity_scores = np.array([1.] * len(preds))

        # Style strength score
        if not ignore_style:
            probs = []
            if self.cls_metric_name == 'oracle':
                with torch.no_grad():
                    for sample in preds:            
                        # If there is a tokenizer, then it means that we are doing sentiment classification and using BERT-classifiers
                        input = self.cls_tokenizer.encode(sample, return_tensors="pt", max_length=512, truncation=True).to(self.device)
                        pred = self.cls_model(input)
                        positive_prob = torch.softmax(pred['logits'], dim=1)[0][1]
                        target_prob = positive_prob.cpu().item()
                        if self.tgt_style in ['negative', 'formal', 'modern']:
                            target_prob = 1. - target_prob
                        probs.append(target_prob)
            if self.cls_metric_name == 'mlm':
                orig_style_token = self.cls_tokenizer.encode_plus(self.src_style)['input_ids'][1]
                target_style_token = self.cls_tokenizer.encode_plus(self.tgt_style)['input_ids'][1]

                probs = []
                for pred in preds:
                    sentence = pred
                    text = f'The following text is {self.cls_tokenizer.decode(self.cls_tokenizer.mask_token_id)}: {sentence}'
                    input = self.cls_tokenizer(text, return_tensors='pt', truncation=True, max_length=128).to(self.device)
                    mask_index = torch.where(input["input_ids"][0] == self.cls_tokenizer.mask_token_id)
                    masked_output = self.cls_model(**input)
                    logits = masked_output.logits
                    softmax = F.softmax(logits, dim = -1)
                    mask_word = softmax[0, mask_index, :]
                    full_probability = mask_word[0]
                    orig_style_prob = full_probability[orig_style_token]
                    target_style_prob = full_probability[target_style_token]
                    normalized_prob = target_style_prob / (orig_style_prob  + target_style_prob)
                    probs.append(normalized_prob.cpu())
            style_scores = np.array(probs)
        else:
            style_scores = np.array([1.] * len(preds))

        # Fluency score
        if not ignore_fluency:
            probs = []
            with torch.no_grad():
                for pred in preds:
                    pred_ids = self.ppl_tokenizer(pred, return_tensors='pt', truncation=True).to(self.device)
                    if pred_ids.shape[1] > 1:
                        input_ids = pred_ids
                        labels = pred_ids
                        logits = self.ppl_model(input_ids, labels).logits
                        probs - F.softmax(logits, dim=2).squeeze()
                        sentence_prob = 1.
                        for i in range(input_ids.shape[1]-1):
                            current_probs = probs[i]
                            gt_index = input_ids[0][i+1].cpu().item()
                            gt_prob = current_probs[gt_index]
                            sentence_prob *= gt_prob.cpu().item()
                    else:
                        sentence_prob = 0.
                    probs.append(sentence_prob)
            fluency_scores = np.array(probs)
        else:
            fluency_scores = np.array([1.] * len(preds))

        if sum_rank and ignore_fluency:
            total_probs = (1-sim_weight) * style_scores + sim_weight * similarity_scores
            # print(f'sentiment scores: {sentiment_scores}')
            # print(f'similarity scores: {similarity_scores}')
            # print(f'total propbs: {total_probs}')
            # exit()
        else:
            total_probs = style_scores * similarity_scores * fluency_scores

        # Get max score and its index
        index = np.argmax(total_probs)
        # score = np.max(total_probs)   
        score = np.mean(total_probs)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
        return score, index
        
 
if __name__ == "__main__":
    main()

# class Rerank():
#     '''
#     attributes:
#         similarity_metric
#     '''
#     def __init__(self,
#                  sim_metric_name,
#                  style_metric_name) -> None:
#         self.sim_metric_name = sim_metric_name
#         self.style_metric_name = style_metric_name

#     def rerank():
#         pass





    