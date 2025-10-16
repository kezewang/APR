import json
from typing import List
import numpy as np

def get_examplar_dict(examplar_list):
    '''Get Examplar dict for few shot

    Args:
        examplar_list ('list of tuple'): List of examplar tuple
            -tuple: ('negative', 'this place is awful!', 'positive', 'this place is amazing!')
    '''
    examplar_dict = dict()
    for i, examplar_tuple in enumerate(examplar_list):
        style_1, style_1_examplar, style_2, style_2_examplar = examplar_tuple
        examplar_dict[f"{style_1}_examplar_{i+1}"] = style_1_examplar
        examplar_dict[f"{style_2}_examplar_{i+1}"] = style_2_examplar
    return examplar_dict

def make_batch(data: List, batch_size):
    if isinstance(batch_size, int):
        data_size = len(data)
        idxs = range(0, data_size, batch_size)
        data_batch = []
        for idx in idxs:
            if idx + batch_size >= data_size:
                data_batch.append(data[idx:])
            else:
                data_batch.append(data[idx: idx+batch_size])
    elif isinstance(batch_size, list):
        data_batch = []
        start_idx = 0
        for i, batch in enumerate(batch_size):
            end_idx = start_idx + batch
            data_batch.append(data[start_idx:end_idx])
            start_idx = end_idx
    return data_batch


def construct_sentence_pairs(examples):
    '''
    构造相似句对：[CLS]sent_a[SEP]sent_b[SEP]
    '''
    sent_pairs = [] 
    for text in examples['text']:
        text = json.loads(text)
        sent_a, sent_b = text['text'], text['synonyms'][0]
        sent_a, sent_b = truncate(sent_a), truncate(sent_b)
        sent_pairs.append([sent_a, sent_b])
        sent_pairs.append([sent_b, sent_a])
    return {"sent_pairs": sent_pairs}

def add_specific_columns(examples):
    labels_list = []
    segment_ids_list = []
    for input_ids in examples['input_ids']:
        labels_list.append(input_ids)
    for token_type_ids in examples['token_type_ids']:    
        segment_ids_list.append(token_type_ids)
    return {"labels": labels_list, "segment_ids": segment_ids_list}

def truncate(text):
    """截断句子
    """
    seps, strips = u'\n。！？!?；;，, ', u'；;，, '
    return text_segmentate(text, max_len - 2, seps, strips)[0]
    
def text_segmentate(text, max_len, seps='\n', strips=None):
    """将文本按照标点符号划分为若干个短句
    """
    text = text.strip().strip(strips)
    if seps and len(text) > max_len:
        pieces = text.split(seps[0])
        text, texts = '', []
        for i, p in enumerate(pieces):
            if text and p and len(text) + len(p) > max_len - 1:
                texts.extend(text_segmentate(text, max_len, seps[1:], strips))
                text = ''
            if i + 1 == len(pieces):
                text = text + p
            else:
                text = text + p + seps[0]
        if text:
            texts.extend(text_segmentate(text, max_len, seps[1:], strips))
        return texts
    else:
        return [text]

import random
def down_sampling(data):
    '''Down sampling best prompt id
    args:
        data: list of line
    '''
    train_best_label_text_dict = {}
    for d in data:
        if len(d['text'].split(' ')) < 5:
            continue
        label = d['label']
        label = int(label)
        if label not in list(train_best_label_text_dict.keys()):
            train_best_label_text_dict[label] = [d]
        else:
            train_best_label_text_dict[label].append(d)
    ### 对训练数据采样
    min_num = 1000000
    for k in train_best_label_text_dict.keys():
        if len(train_best_label_text_dict[k]) < min_num:
            min_num = len(train_best_label_text_dict[k])
    # print(min_num)

    data_sampled = []
    for k in train_best_label_text_dict.keys():
        sample_num = len(train_best_label_text_dict[k])
        if sample_num >= min_num:
            idxs = random.sample(range(sample_num), min_num)
            # idxs = np.random.randint(min_num, size=min_num)
            # print(idxs)
            # print(len(set(idxs)))
            for id in idxs:
                data_sampled.append(train_best_label_text_dict[k][id])
            # print(data_sampled)
    return data_sampled

import json
import pandas as pd

class DataLoader():
    '''
    1. 原始文本数据（'text'）、对应的prompt标签（'labels'）以及prompt对应的分数（'scores'）
    2. 标签->Prompt的映射关系
    3. 构建原始数据集（Dataframe格式）
    '''
    def __init__(self, scores_data_path, label_prompt_dict, src_style, tgt_style, examplar_list=[]) -> None:
        '''
        args:
            scores_data_path: path of 'xxx_all-scores_xxx'
            label_prompt_dict: label -> prompt
            src_style: str. source style.
            tgt_style: str. target style.
        '''
        self.src_style = src_style
        self.tgt_style = tgt_style
        self.examplar_dict = get_examplar_dict(examplar_list=examplar_list)
        self.scores_data = self.read_scores_data(scores_data_path) # list of raw data line
        self.label_prompt_dict = label_prompt_dict
        # Construct data in 'Dataframe' format
        self.data_df = self.constrcut_data_df(
            scores_data=self.scores_data,
            label_prompt_dict=label_prompt_dict
        )
        self.data_df_with_label_score = self.data_df
        self.sampled_data_df = self.dowm_sampling()
        self.sampled_data_df_with_label_score = self.sampled_data_df

        label_columns = [col for col in self.data_df.columns.to_list() if 'label' in col]
        score_columns = [col for col in self.data_df.columns.to_list() if 'score' in col]
        label_columns.extend(score_columns)
        columns = label_columns
        self.data_df = self.data_df.drop(columns=columns)
        self.sampled_data_df = self.sampled_data_df.drop(columns=columns)
        # print(self.data_df.columns) # ['text', 'prompt_0', 'prompt_1', ..., 'prompt_N']
        
    def read_scores_data(self, scores_data_path):
        data = []
        with open(scores_data_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = json.loads(line) 
                if len(line['text'].split(' ')) < 4: # data length > 5
                    continue
                data.append(line)
        return data
    
    def constrcut_data_df(self, scores_data, label_prompt_dict):
        '''Using 'scores_data' and 'label_prompt_dict' construct raw training data(dataframe)
        args:
            scores_data: 
            label_prompt_dict: dict. 
        '''
        scores_data = self.scores_data
        label_prompt_dict = self.label_prompt_dict
        prompts_num = len(label_prompt_dict)
        examplar_dict = self.examplar_dict

        text_list = [] # list of text: [text1, text2, ..., textn]
        prompt_list = [] # list of list of prompts: [[p1],[p2],..., [pn]]
        label_list = [] # list of list of labels: [[label1],[label2],...,[labeln]]
        scores_list = []
        for _ in range(prompts_num):
            prompt_list.append([])
            label_list.append([])
            scores_list.append([])


        for d in scores_data:
            # print(d)
            # print(type(d))
            # print(d.keys())
            # exit()
            if 'labels' not in d.keys():
                print('****************',d )
            # exit()
            text = d['text']
            text_list.append(text)
            labels = d['labels']
            scores = d['scores']
            sorted_labels = sorted(labels, key=lambda k: scores[k-min(labels)], reverse=True)
            sorted_scores = sorted(scores, reverse=True)
            # print('sorted labels: ', sorted_labels)
            for i, l in enumerate(sorted_labels):
                prompt = label_prompt_dict[l]
                if isinstance(prompt, dict):
                    prompt = format_prompt(text, prompt, examplar_dict)
                    # print(prompt)
                    # exit()
                prompt_list[i].append(prompt)
                label_list[i].append(l)
                scores_list[i].append(sorted_scores[i])
        # print('text list size: ', len(text_list))
        # print('prompt list size: ', len(prompt_list[0]))

        data_df = pd.DataFrame()
        data_df['text'] = text_list
        for i in range(prompts_num):
            data_df[f'prompt_{i}'] = prompt_list[i]
            data_df[f'label_{i}'] = label_list[i]
            data_df[f'score_{i}'] = scores_list[i]
        # print('data_df columns: ', list(data_df.columns))
        return data_df

    def dowm_sampling(self,):
        data_df = self.data_df
        label_0_df = data_df['label_0']
        labels = set(label_0_df.values)
        min_sample_num = 500
        # for label in labels:
        #     if data_df[data_df['label_0'] == label].shape[0] < min_sample_num:
        #         min_sample_num = data_df[data_df['label_0'] == label].shape[0]

        sampled_data = []
        for label in labels:
            # import pdb

            sampled = data_df[data_df['label_0'] == label]
            if sampled.shape[0] < min_sample_num:
                sampled = sampled.sample(frac=1.).values.tolist()
            else:
                sampled = sampled.sample(n=min_sample_num).values.tolist()
            sampled_data.extend(sampled)
            # pdb.set_trace()
        sampled_data_df = pd.DataFrame(sampled_data)
        sampled_data_df.columns = data_df.columns
        # pdb.set_trace()
        return sampled_data_df
    
def format_prompt(text, prompt_dict, examplar_dict=None):
    '''Format prompt with text, styles, delimiters
    args:
        text: str. Sentence to be transfered.
        prompt_dict: dict. format: {'labe': xxx, 'src_style_word': xxx, 'tgt_style_word': xxx, 'prompt_word': xxx, 'delimiter_word':xxx}
    return:
        prompt: str. discrete formatted prompt tokens
    '''
    # import pdb
    # pdb.set_trace()
    prompt_template = prompt_dict['prompt_word']
    if 'delimiter_word' in prompt_dict.keys():
        delim_left, delim_right = prompt_dict['delimiter_word'][0], prompt_dict['delimiter_word'][1]
    if 'source_style' in prompt_template:
        prompt = prompt_template.format(
            source_style=prompt_dict['src_style_word'],
            target_style=prompt_dict['tgt_style_word'],
            source_sentence=delim_left + text + delim_right,
            delimiter=delim_left
        )
        return prompt
    elif 'target_style' not in prompt_template:
        if examplar_dict is None:
            prompt = prompt_template.format(
                source_sentence=text,
            )
        else:
            examplar_dict['source_sentence']=text
            prompt = prompt_template.format_map(examplar_dict)
        return prompt
    else:
        prompt = prompt_template.format(
            target_style=prompt_dict['tgt_style_word'],
            source_sentence=delim_left + text + delim_right,
            delimiter=delim_left
        )
        return prompt

def get_bar(score):
    '''Get positive sample's score bar.

    Args:
        scores (`pandas.Dataframe`): all prompt scores of `one` sample in `one` line.
    
    Returns:
        bar (`float`): score's bar, above which is positive.
    '''
    bar = 0.
    while(True):
        mean = score.mean()
        std = score.std(ddof=0)
        eps = 1e-10
        bar = mean + std - eps
        pos_num = score[score >= bar].shape[0]
        if pos_num == 0:
            score = score[score >= mean]
            continue
        break
    return bar

# 对每一个类别的预测结果
def get_class_balanced_weight(data_label_score_df, beta):
    pos_lable_count_dict = dict()
    score_cols = [col for col in data_label_score_df.columns if 'score' in col]
    for i in range(len(score_cols)):
        pos_lable_count_dict[i] = 0
    for i, row in data_label_score_df.iterrows():
        score = row[score_cols]
        bar = get_bar(score=score)
        for idx in range(1, row.shape[0], 3):
            score_idx = idx+2
            label_idx = idx+1
            if row[score_idx] > bar:
                label = row[label_idx]
                
                pos_lable_count_dict[label] += 1
    samples_per_class = list(pos_lable_count_dict.values())
    effective_num = 1.0 - np.power(beta, samples_per_class)
    weights = (1.0 - beta) / np.array(effective_num)
    constant_sum = len(samples_per_class)
    weights = (weights / np.sum(weights) * constant_sum).astype(np.float32)
    balanced_class_weights = weights
    return balanced_class_weights