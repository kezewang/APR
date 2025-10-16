def get_topk_recall(labels, scores, topk_list):
    '''Caculate top-k retrieval accuracy

    Args:
        labels (`List of int`): 

        - `1` means positive sample
        - `0` means negative sample

        scores (`List of float`): relevant score predicted

        topk_list (`List of int`): list of k values.

    Returns:
        topk_acc (`dict`): Anverage under the curve.

    '''
    # pos_num = len(list(filter(lambda s: s == 1, labels)))
    pos_num = 1
    sorted_idx = sorted(range(len(labels)), key=lambda x: scores[x], reverse=True)
    topk_acc = dict()
    for k in topk_list:
        pred_num = 0
        for idx in sorted_idx[:k]:
            label = labels[idx]
            # pred_num += label
            if label == 1: 
                pred_num = 1
        topk_acc[k] = 1. * pred_num / pos_num
    return topk_acc

def get_auc(labels, scores):
    '''Caculate AUC for text
    
    Args:
        labels (`List of int`): 

        - `1` means positive sample
        - `0` means negative sample
        
        scores (`List of float`): prediction of score function
    Returns:
        auc (`float`): Anverage under the curve.
            `auc` = [0, 1]
    '''
    posNum = len(list(filter(lambda s: s == 1, labels)))

    if posNum > 0:
        negNum = len(labels) - posNum
        if negNum == 0:
            auc = 1.
            return auc
        sorted_idx = sorted(range(len(scores)), key=lambda x: scores[x])
        

        posRankSum = 0
        for j, l in enumerate(labels):
            if l == 1:
                posRankSum += sorted_idx.index(j) + 1
        auc = (posRankSum - posNum* (posNum + 1) / 2) / (posNum * negNum)

    return auc

import torch
from utils.data import get_bar
from sklearn.metrics import precision_recall_curve
import numpy as np
with torch.no_grad():
    def get_point_wise_thresholds_by_f_measure(model, tokenizer, data_df, device, beta=0.5, topk_pos=-1):
        '''Get point-wise thresholds by F measure
        
        Args:
            data_df (`pandas.Dataframe`): Data with label and score in `Dataloader`

            beta (`float`): beta of F-score

        Returns:
            class_thresholds (`List of float`): Thresholds of each prompt class with max `beta` F-measure 
        '''
        model.eval()
        label_columns = [col for col in data_df.columns.to_list() if 'label' in col]
        
        class_labels_y_true_dict = dict()
        class_labels_y_pred_dict = dict()
        for i in range(len(label_columns)):
            class_labels_y_true_dict[i] = []
            class_labels_y_pred_dict[i] = []

        score_columns = [col for col in data_df.columns.to_list() if 'score' in col]
        gt_score_df = data_df[score_columns]
        gt_class_label = data_df[label_columns]
        label_columns.extend(score_columns)
        columns = label_columns
        data_df = data_df.drop(columns=columns)


        for i, row in data_df.iterrows():
            samples = row.to_list()[1:]
            scores = gt_score_df.loc[i]
            class_labels = gt_class_label.loc[i]
            
            samples_tokenized = tokenizer(samples, padding='longest', return_tensors='pt').to(device)
            pred_score = model.score_function(**samples_tokenized)
            pred_probs = torch.nn.functional.sigmoid(pred_score)
            pred_score_np = pred_score.detach().clone().cpu().numpy()
            pred_probs_np = pred_probs.detach().clone().cpu().numpy()
            labels = np.zeros_like(pred_score_np)
            bar = get_bar(score=scores)

            for i, (score, pred_prob) in enumerate(zip(scores, pred_probs_np)):
                if topk_pos > 0:
                    if i < topk_pos:
                        label=1
                    else:
                        label=0
                else:
                    if score >= bar:
                        label = 1
                    else:
                        label = 0
                labels[i] = label
                class_label = class_labels[i]
                class_labels_y_true_dict[class_label].append(label)
                class_labels_y_pred_dict[class_label].append(pred_prob)

        class_thresholds = []
        for i in class_labels_y_true_dict.keys():
        
            y_true = np.array(class_labels_y_true_dict[i])
            y_pred = np.array(class_labels_y_pred_dict[i])
            precision, recall, thresholds = precision_recall_curve(
                y_true,
                y_pred
            )
            target = ((1 + beta**2) * precision * recall) / (beta**2 * precision + recall + 1e-10)
            max_index = np.argmax(target)
            threshold = thresholds[max_index]
            class_thresholds.append(threshold)

        return class_thresholds