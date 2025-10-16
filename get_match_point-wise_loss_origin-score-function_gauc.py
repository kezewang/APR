import argparse
import json
import torch
import torch.nn as nn
from models.textmatch import RepresentationBasedModel, InteractionBasedModel, RankNet, PointWiseNet
from transformers import(
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    get_constant_schedule,
)
from utils.seed import seed_everything
from typing import List
from random import shuffle
from tqdm import tqdm
import os
from scipy import stats
import numpy as np
from utils.prompt import get_label_prompt_dict
from utils.data import make_batch
import matplotlib.pyplot as plt
import logging
import pandas as pd
from warnings import warn

from utils.data import down_sampling, DataLoader, get_bar, get_class_balanced_weight
from utils.eda_nlp.code.eda import eda

from models.lmadapter import LMAdaptorModel
from utils.prompt import DATASET_DICT
from utils.metric import get_topk_recall, get_auc

def df_to_point_wise_loss_sample(data_df, num_neg=-1, topk_pos=1, label_smooth=0, score_adaptive=0, alpha=0.5, beta=0.0, class_weight=None):
    min_batch_size = 0 # 最小批量大小
    data_samples = [] # [[text0, prompt+, prompt-], [text1, prompt+, prompt-]]
    for i, row in data_df.iterrows():
        # 文本
        text = row['text']
        # prompt正样本
        if label_smooth == 0:
            # for i in range(topk_pos):
            #     prompt_pos = row[f'prompt_{i}']
            #     data_samples.append((text, prompt_pos, 1, alpha, 1.))
            #     # prompt负样本
            # if num_neg == -1:
            #     ### 没有进行采样
            #     prompt_neg = row[1+topk_pos:] # 候选中非正样本的prompt都作为负样本
            #     for p in prompt_neg:
            #         data_samples.append((text, p, 0, 1-alpha, 1.))
            #     min_batch_size = len(prompt_neg)
                
            # else:
            #     prompt_neg = row[1+topk_pos:] # 候选中非正样本的prompt都作为负样本
            #     for _ in range(num_neg):
            #         neg_idx = np.random.randint(low=1+topk_pos, high=len(data_df.columns))
            #         data_samples.append((text, row[neg_idx], 0, 1-alpha, 1.))

            ### top考虑分数重复的
            idxs = row.index
            score_idxs = [idx for idx in idxs if 'score' in idx]
            scores = row[score_idxs].to_list()
            scores_set = set(scores)
            if topk_pos > len(scores_set):
                topk_score = -1
            else:
                topk_score = sorted(list(scores_set), reverse=True)[topk_pos-1]
            prompt_idxs = [idx for idx in idxs if 'prompt_' in idx]
            prompts = row[prompt_idxs].to_list()
            for s, p in zip(scores, prompts):
                if (s - topk_score) >= 0:
                    data_samples.append((text, p, 1, alpha, 1.))
                else:
                    data_samples.append((text, p, 0, 1-alpha, 1.))
        elif label_smooth == 1:
            if score_adaptive == 0:
                for i, idx in enumerate(range(1, len(row), 3)):
                    prompt = row[idx]
                    if i < topk_pos:
                        score = row[idx+2]
                        data_samples.append((text, prompt, score))
                    else:
                        score = 0
                        data_samples.append((text, prompt, score))
            if score_adaptive == 1:
                idxs = row.index
                score_idxs = [idx for idx in idxs if 'score' in idx]
                scores = row[score_idxs]
                bar = get_bar(score=scores)

                # weight = scores_np / scores_np.sum()
                count = 0
                for i, idx in enumerate(range(1, len(row), 3)):
                    prompt = row[idx]
                    label = row[idx+1]
                    if row[idx+2] > bar: # + std:
                    # if row[idx+2] > mean + std:
                        score = 1
                        # score = row[idx+2]
                        if beta == 0.:
                            data_samples.append((text, prompt, score, alpha, 1.))
                        else:
                            data_samples.append((text, prompt, score, alpha, class_weight[label]))
                        
                        count += 1 
                    else:
                        score = 0
                        if beta == 0.:
                            data_samples.append((text, prompt, score, 1 - alpha, 1.))
                        else:
                            data_samples.append((text, prompt, score, 1 - alpha, class_weight[label]))
        else:
            raise ValueError('`label_smooth` should be `1` or `0`')
    return data_samples, min_batch_size

def word_level_data_aug(data_df, num_aug, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, p_rd=0.1):
    '''Data augmentation in word-level. operations include: 1. synomy replace; 2. random insertion; 3. random deletion; 4. random swap
    args:
        data_df: Dataframe. columns=['text', 'prompt0', 'prompt1', ...]
        num_aug: int. Number of augmentation for one data sample
        alpha_sr: float. Portion of replace words. At least replace 1 word.
        alpha_ri: float. Portion of insertion words. At least insertion 1 word.
        alpha_rs: float. Portion of swap words. At least swap 1 time.
        p_rd: float. Probability of deletion.
    return:
        data_aug_pd: Dataframe. data after word-level augmentation. the format is same with data_df
    '''
    new_rows = []
    for index, row in data_df.iterrows():
        text = row['text']
        # print(text)
        prompts = list(row.iloc[1:])
        text_aug = eda(text, alpha_sr=alpha_sr, alpha_ri=alpha_ri, alpha_rs=alpha_rs, p_rd=p_rd, num_aug=num_aug)
        for t in text_aug:
            new_row = [t]
            new_row.extend(prompts)
            # print(new_row)
            new_rows.append(new_row)
    data_aug_pd = pd.DataFrame(new_rows)
    data_aug_pd.columns = data_df.columns
    return data_aug_pd

with torch.no_grad():
    def point_wise_evaluate(model, tokenizer, data_df, device, topk_pos=-1, topk_list=[1]):
        '''Evaluate model using point-wise loss
        '''
        model.eval()
        auc_list = []
        label_columns = [col for col in data_df.columns.to_list() if 'label' in col]
        score_columns = [col for col in data_df.columns.to_list() if 'score' in col]
        gt_score_df = data_df[score_columns]
        label_columns.extend(score_columns)
        columns = label_columns
        data_df = data_df.drop(columns=columns)
        group_weight = []
        topk_acc_dict = dict()
        # Initialization `topk_acc_dict`
        for k in topk_list:
            topk_acc_dict[k] = []
        for i, row in data_df.iterrows():
            count = 0
            weight = 0.
            samples = row.to_list()[1:]
            scores = gt_score_df.loc[i]
            
            samples_tokenized = tokenizer(samples, padding='longest', truncation=True, max_length=512, return_tensors='pt').to(device)

            try:
                pred_score = model.score_function(**samples_tokenized)
                pred_score_np = pred_score.detach().clone().cpu().numpy()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(row.to_list()[0])
                    warn('OOV occured during evaluation, You skip this data point. Check if it is EXPECTED.')
                    continue
                    # warn('OOV occured during evaluation, You choose split data in two chunks. Check if it is EXPECTED.')
                    # pred_score_list = []
                    # # half samples if oov
                    # half_len = int(len(samples) / 2)
                    # for half_samples in [samples[:half_len], samples[half_len:]]:
                    #     half_samples_tokenized = tokenizer(half_samples, padding='longest', truncation=True, max_length=512, return_tensors='pt').to(device)
                    #     import pd
                    #     half_pred_score_pt = model.score_function(**half_samples_tokenized)
                    #     half_pred_score_np = half_pred_score_pt.detach().clone().cpu().numpy()
                    #     pred_score_list.append(half_pred_score_np)
                    # pred_score_np = np.concatenate((pred_score_list[0], pred_score_list[1]), axis=0)
                         
            labels = np.zeros_like(pred_score_np)
            if topk_pos > 0:
                scores_set = set(scores)
                if topk_pos > len(scores_set):
                    topk_score = -1
                else:
                    topk_score = sorted(list(scores_set), reverse=True)[topk_pos-1]
                for i, score in enumerate(scores):
                    if (score - topk_score)>=-1e-4: # + std:
                        label = 1
                    else:
                        label = 0
                    labels[i] = label
                    # import pdb
                    # pdb.set_trace()

            else:
                bar = get_bar(score=scores)
                for i, score in enumerate(scores):
                    if score >= bar: # + std:
                        label = 1
                        count += 1
                        weight += score
                    else:
                        label = 0
                    labels[i] = label
                # group_weight.append((weight/count))
            labels_np = np.array(labels)
            if labels_np.sum() == 0:
                import pdb
                pdb.set_trace()
            auc = get_auc(labels, pred_score_np)
            auc_list.append(auc)
            topk_acc = get_topk_recall(labels, pred_score_np, topk_list)
            for topk, v in topk_acc.items():
                topk_acc_dict[topk].append(v)
            
        # group_weight = np.array(group_weight) / np.array(group_weight).sum()
        # import pdb
        # pdb.set_trace()
        # return (np.array(auc_list) * group_weight).sum()
        for topk, v in topk_acc_dict.items():
            v = np.array(v).mean()
            topk_acc_dict[topk] = v
        return np.array(auc_list).mean(), topk_acc_dict



def main():
    seed_everything()

    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data_path', type=str, help='all scores dev data')
    parser.add_argument('--dev_data_path', type=str, help='all scores dev data')
    parser.add_argument('--test_data_path', type=str, help='all scores test data')
    parser.add_argument('--mapping_path', type=str)

    parser.add_argument('--model_name', type=str, default="bert")
    parser.add_argument('--dataset_name', type=str, default="yelp_trian_clean_train_v2_start-idx-0_end-idx-10000")

    parser.add_argument('--src_style', type=str, default='positive')
    parser.add_argument('--tgt_style', type=str, default='negative')

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--eval_step', type=int, default=1500)
    parser.add_argument('--log_step', type=int, default=1500)

    parser.add_argument("--model_save_dir", type=str, default='models/prompt_match')

    parser.add_argument("--model_type", type=str, default='interaction')
    parser.add_argument("--is_siam", type=bool, default=False)
    parser.add_argument("--is_from_pretrained", type=bool, default=False)
    parser.add_argument('--pretrained_model_name_or_path', type=str, default="models/pretrained_lms/bert_base_cased")
    parser.add_argument("--pooling", type=str, default='cls')
    parser.add_argument("--num_labels", type=int, default=20)
    parser.add_argument("--loss_name", type=str, default='regression')

    parser.add_argument("--is_binary_classification", type=bool, default=False)
    parser.add_argument("--early_stop", type=bool, default=False)
    
    parser.add_argument('--train_mode', type=str, default='pair_wise') # 'pair_wise' 'point_wise'

    parser.add_argument("--debug", type=int, default=-1)
    
    parser.add_argument("--do_data_sample", type=str, default=None)

    parser.add_argument("--num_aug", type=int, default=-1)
    parser.add_argument("--alpha_sr", type=float, default=None)
    parser.add_argument("--p_rd", type=float, default=None)
    parser.add_argument("--alpha_ri", type=float, default=None)
    parser.add_argument("--alpha_rs", type=float, default=None)

    parser.add_argument("--num_neg", type=int)
    parser.add_argument("--prompt_format", type=str, default='format')
    parser.add_argument("--topk_pos", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--score_weight", type=float)
    parser.add_argument("--label_smooth", type=int)
    parser.add_argument("--score_adaptive", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--beta", type=float)

    parser.add_argument('--dataset', type=str)
    parser.add_argument('--num_examplars', type=int, default=0)


    args = parser.parse_args()

    # 模型保存路径
    model_save_dir = args.model_save_dir
    dataset_name = args.dataset_name
    model_name = args.model_name
    src_style = args.src_style
    setting = ''
    if args.model_type == 'interaction':
        setting += 'interaction'
    else:
        setting += 'representation'
    if args.is_siam:
        setting += '_siam'
    else:
        setting += '_sep'
    if args.loss_name == 'classification':
        setting += '_classification'
    else:
        setting += '_regression'
    assert args.train_mode == 'point_wise' or args.train_mode == 'pair_wise', 'Yous should set "--train_mode" in "pair_wise" or "point_wise"'
    if args.train_mode == 'point_wise':
        setting += '_point_wise'
    else:
        raise ValueError(f'Value Error `args.train_mode`: :{args.train_mode}')
    # ---------------------------------------
    if args.is_from_pretrained:
        setting += '_from_pretrained'
    else:
        setting += '_from_scratch'
    # ------------------------------------------
    if args.do_data_sample == 'down_sampling':
        setting += '_down_sampling'
    if args.num_aug > 0:
        setting += '_aug'
    setting += '_' + args.prompt_format

    print(f'*** Label Smooth: {args.label_smooth} | Score Adaptive: {args.score_adaptive}')

    train_hyper_param = f'lr-{args.lr}_bs-{args.batch_size}_epoch-{args.num_epochs}_num-neg-{args.num_neg}_pooling-{args.pooling}_topk-pos-{args.topk_pos}_gamma-{args.gamma}_label-smooth-{args.label_smooth}_score_adaptive-{args.score_adaptive}_alpha-{args.alpha}_beta-{args.beta}'
    print(f'*** {train_hyper_param}')
    model_save_dir = os.path.join(model_save_dir, dataset_name, model_name, src_style, setting, train_hyper_param)
    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)
    model_save_path = os.path.join(model_save_dir, 'pytorch_model.bin')
    print(f'*** Model will be saved at {model_save_path}')
    
    # 设置日志
    logfile = os.path.join(model_save_dir, 'train.log')
    logger = logging.getLogger()
    fHandler = logging.FileHandler(logfile, mode='w')
    formatter = logging.Formatter(
        fmt="[ %(asctime)s ][%(levelname)s] %(message)s",
        datefmt="%a %b %d %H:%M:%S %Y"
    )
    fHandler.setFormatter(formatter)
    fHandler.setLevel(logging.INFO)
    logger.addHandler(fHandler)
    logger.setLevel(logging.INFO)
    

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')

    # 加载模型
    pretrained_model_name_or_path = args.pretrained_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path)
    train_mode = args.train_mode
    model_type = args.model_type
    print('*** Point-wise training...')
    assert model_type == 'interaction', 'You should use "interaction" type model as score function, when using `point-wise` training'
    if args.model_name == 'llm':
        print('*** LLM model from pretrained')
        score_function = LMAdaptorModel(
            pretrained_model_name_or_path,
            device=device,
            hidden_size=2048,
            logit_bias=0.0
        )
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path)
        tokenizer.padding_side = 'left'
        tokenizer.pad_token = tokenizer.eos_token
        score_function.llm.generation_config.pad_token_id = score_function.llm.generation_config.eos_token_id
    else:
        score_function = InteractionBasedModel(
            model_name=args.model_name,
            pooling=args.pooling,
            loss_name=args.loss_name,
            is_from_pretrained=args.is_from_pretrained,
            pretrained_model_name_or_path=args.pretrained_model_name_or_path,
            num_labels=args.num_labels,
            embed_dim=300,
            vocab_size=len(tokenizer)
        )
    model = PointWiseNet(
        score_function=score_function,
        gamma=args.gamma,
    ).to(device=device)

    logging.info(f'Focal Loss: gamma {args.gamma} | alpha {args.alpha}')
    
    # 设置风格
    src_style = args.src_style
    tgt_style = args.tgt_style

    # 加载训练数据
    num_examplars = args.num_examplars
    examplar_list = []
    if num_examplars > 0:
        examplar_list = DATASET_DICT[args.dataset]['examples'][:args.num_examplars]

    label_prompt_dict = get_label_prompt_dict(
        mapping_path=args.mapping_path,
        tgt_style=tgt_style,
        is_format=False,
    )
    data_path = args.train_data_path
    dev_data_path = args.dev_data_path

    data_loader = DataLoader(scores_data_path=data_path, label_prompt_dict=label_prompt_dict, src_style=src_style, tgt_style=tgt_style, examplar_list=examplar_list)
    dev_data_loader = DataLoader(scores_data_path=dev_data_path, label_prompt_dict=label_prompt_dict, src_style=src_style, tgt_style=tgt_style, examplar_list=examplar_list)
    if args.label_smooth == 0:
        # data_df = data_loader.data_df.sample(1000, random_state=42)
        # train_data_df = data_loader.data_df
        # dev_data_df = dev_data_loader.data_df
        train_data_df = data_loader.data_df_with_label_score
        dev_data_df = dev_data_loader.data_df_with_label_score
    else:
        train_data_df = data_loader.data_df_with_label_score
        dev_data_df = dev_data_loader.data_df_with_label_score


    if args.beta > 0:
        class_weight = get_class_balanced_weight(
            data_label_score_df=data_loader.data_df_with_label_score,
            beta=args.beta,
        )
        logging.info(f'Class weight: {class_weight}')
        print(f'*** Class weight: {class_weight}')
    else:
        class_weight = None

    print(f'*** Dev Data size: {dev_data_df.shape[0]}')
    print(f'*** Train Data size: {train_data_df.shape[0]}')
    ## 数据增强
    num_aug = args.num_aug
    if args.num_aug > 0: # 词级别数据增强
        print('*** Do data augmentation (word-level)...')
        alpha_sr = args.alpha_sr
        alpha_ri = args.alpha_ri
        alpha_rs = args.alpha_rs
        p_rd = args.p_rd
        logging.info(f'Data augmentation setting: num_aug:{num_aug} | alpha_sr:{alpha_sr} | alpha_rd:{p_rd} | alpha_ri:{alpha_ri} | alpha_rs:{alpha_rs}')
        train_data_df = word_level_data_aug(
            data_df=train_data_df,
            num_aug=num_aug,
            alpha_sr=alpha_sr,
            alpha_ri=alpha_ri,
            alpha_rs=alpha_rs,
            p_rd=p_rd
        )
        print(f'*** Train Data size (After word-level data augmentation): {train_data_df.shape[0]}')
        train_data_df = train_data_df.sample(frac=1.)
    
    if args.debug > 0:
        print(f'*** You choose {args.debug} train samples to debug')
        train_data_df = train_data_df[:args.debug]

    num_neg = args.num_neg
    if num_neg > 0:
        logging.info(f'number of negative samples is {num_neg}')
    else:
        logging.info(f'number of negative samples is {all}')
    train_data, _ = df_to_point_wise_loss_sample(train_data_df, num_neg=num_neg, topk_pos=args.topk_pos, label_smooth=args.label_smooth, score_adaptive=args.score_adaptive, alpha=args.alpha, beta=args.beta, class_weight=class_weight)
    
    ### 随机打乱训练数据
    shuffle(train_data)

    batch_size = args.batch_size
    train_data_batch = make_batch(
        data=train_data,
        batch_size=batch_size,
    )

    # 测试集
    test_data_path = args.test_data_path
    test_dataloader = DataLoader(test_data_path, label_prompt_dict, src_style=src_style, tgt_style=tgt_style, examplar_list=examplar_list)
    if args.label_smooth == 0:
        # data_df = data_loader.data_df.sample(1000, random_state=42)
        test_data_df = test_dataloader.data_df
    else:
        test_data_df = test_dataloader.data_df_with_label_score
    
    test_data_df = test_dataloader.data_df_with_label_score
    
    # test_data_df= test_dataloader.data_df
    print(f'*** Test Data size: {test_data_df.shape[0]}')


    # 训练相关
    batch_size = args.batch_size
    lr = args.lr
    num_epochs = args.num_epochs
    eval_step = args.eval_step
    log_step = args.log_step

    params = filter(lambda x: x.requires_grad, model.parameters())
    # name_not_requires_grad = []
    # for n, p in model.named_parameters():
    #     if p.requires_grad is True:
    #         name_not_requires_grad.append(n)
    # print(name_not_requires_grad)
    # exit()
    optimizer = torch.optim.Adam(
        params=params,
        lr=lr,
        # weight_decay=args.weight_decay,
    )
        
    # )
    # optimizer = torch.optim.SGD(
    #     params=params,
    #     lr=lr,
    # )
    num_training_steps = num_epochs
    if args.model_name == 'textcnn':
        scheduler = get_constant_schedule(optimizer=optimizer)
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_training_steps * 0.0,
            num_training_steps=num_training_steps
        )
    # scheduler = get_constant_schedule(optimizer=optimizer)
    

    best_dev_auc = 0.
    best_dev_top1_recall = 0.
    tab = 0
    train_loss_list = []
    train_auc_list = []
    dev_auc_list = []
    test_auc_list = []

    # 绘制损失曲线
    for e in range(num_epochs):
        num_neg = args.num_neg
        if num_neg > 0:
            logging.info(f'number of negative samples is {num_neg}')
        else:
            logging.info('number of negative samples is all')
        train_data, _ = df_to_point_wise_loss_sample(train_data_df, num_neg=num_neg, topk_pos=args.topk_pos, label_smooth=args.label_smooth, score_adaptive=args.score_adaptive, alpha=args.alpha, beta=args.beta, class_weight=class_weight)
        ### 随机打乱训练数据
        shuffle(train_data)
        
        batch_size = args.batch_size
        train_data_batch = make_batch(
            data=train_data,
            batch_size=batch_size,
        )
        pbar = tqdm(
            iterable=train_data_batch,
            desc=f"Training epochs: {e}"
        )
        steps = 0
        total_loss_list = []

        for batch in pbar:
            optimizer.zero_grad()
            model.train()
            #--------------------------------------------------------
            if args.model_type == 'representation':
                pass
            #     text_batch = [b[0] for b in batch]
            #     prompt_batch = [b[1] for b in batch]
            #     if args.loss_name == 'classification':
            #         labels = torch.tensor([b[2] for b in batch], dtype=torch.long).to(device)
            #     else:
            #         labels = torch.tensor([b[2] for b in batch], dtype=torch.float).to(device)
            #     text_batch_tokenized = tokenizer(
            #         text=text_batch,
            #         padding='longest',
            #         return_tensors='pt'
            #     ).to(device)
            #     text_input_ids, text_attention_mask = text_batch_tokenized.input_ids, text_batch_tokenized.attention_mask
            #     prompt_batch_tokenized = tokenizer(
            #         text=prompt_batch,
            #         padding='longest',
            #         return_tensors='pt'
            #     ).to(device)
            #     prompt_input_ids, prompt_attention_mask = prompt_batch_tokenized.input_ids, prompt_batch_tokenized.attention_mask
            #     logits, loss = model(
            #     text_input_ids,
            #     prompt_input_ids,
            #     text_attention_mask,
            #     prompt_attention_mask,
            #     labels
            # )
            elif args.model_type == 'interaction':
                input_batch = [b[1] for b in batch]
                input_batch_tokenized = tokenizer(input_batch, padding='longest', truncation=True, max_length=512, return_tensors='pt').to(device)
                labels = torch.tensor([b[2] for b in batch], dtype=torch.float).to(device)
                if args.alpha > 0:
                    alphas = torch.tensor([b[3] for b in batch], dtype=torch.float).to(device)
                else:
                    alphas = 0.0
                class_weights = torch.tensor([b[4] for b in batch], dtype=torch.float).to(device)
                loss, p_np, labels_np = model(
                **input_batch_tokenized,
                labels=labels,
                alphas=alphas,
                class_weights=class_weights
                )
                

            total_loss_list.append(loss.item())

            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            steps += 1

            pbar.set_postfix(
                {
                    "loss": "{:.4f}".format(loss.item()),
                    "lr": "{:e}".format(scheduler.get_last_lr()[0])
                    # "lr": "{:e}".format(lr)
                }
            )

            # import pdb
            # pdb.set_trace()
            if steps % log_step == 0:
                logging.info(' Train epoch: {}'.format(e))
                print(f'*** pred: {p_np}')
                print(f'*** gt: {labels_np}')
                # import pdb
                # pdb.set_trace()
                total_loss = sum(total_loss_list)/len(total_loss_list)
                print(
                    "\n*** Train: loss={:.4f}".format(total_loss)
                )
                train_loss_list.append(total_loss)
                logging.info(' \tBatch({:>3}/{:>3}) done. Loss:{:.4f} | Learning rate:{:e}'.format(steps, len(pbar), total_loss, scheduler.get_last_lr()[0]))
                total_loss_list = []


            if steps % eval_step == 0 and args.debug < 0:
                logging.info(' Eval epoch: {}'.format(e))
                if args.loss_name == 'regression':
                    train_auc, train_topk_acc_dict = point_wise_evaluate(
                        model=model,
                        data_df=train_data_df,
                        tokenizer=tokenizer,
                        device=device,
                        topk_pos=args.topk_pos,
                        topk_list=[1, 3, 5]
                    )
                    print("*** Train: AUC:{:.2%} | Topk-Acc: {}".format(train_auc, train_topk_acc_dict))
                    logging.info(' \tBatch({:>3}/{:3}) done(train). AUC:{:.2%} | Topk-Acc:{}'.format(steps, len(pbar), train_auc, train_topk_acc_dict))
                    
                    dev_auc, dev_topk_acc_dict= point_wise_evaluate(
                        model=model,
                        data_df=dev_data_df,
                        tokenizer=tokenizer,
                        device=device,
                        topk_pos=args.topk_pos,
                        topk_list=[1, 3, 5]
                    )
                    print("*** Evaluate: AUC:{:.2%} | Topk-Acc: {}".format(dev_auc, dev_topk_acc_dict))
                    logging.info(' \tBatch({:>3}/{:3}) done(dev). AUC:{:.2%} | Topk-Acc:{}'.format(steps, len(pbar), dev_auc, dev_topk_acc_dict))
                    test_auc, test_topk_acc_dict= point_wise_evaluate(
                        model=model,
                        tokenizer=tokenizer,
                        data_df=test_data_df,
                        device=device,
                        topk_pos=args.topk_pos,
                        topk_list=[1, 3, 5]
                    )
                    print("*** Evaluate: AUC:{:.2%} | Topk-Acc: {}".format(test_auc, test_topk_acc_dict))
                    logging.info(' \tBatch({:>3}/{:3}) done(test). AUC:{:.2%} | Topk-Acc:{}'.format(steps, len(pbar), test_auc, test_topk_acc_dict))
                    
                    dev_auc_list.append(dev_auc)
                    test_auc_list.append(test_auc)
                    train_auc_list.append(train_auc)

                    # import pdb
                    # pdb.set_trace()

                # dev_top1_recall = dev_topk_acc_dict[1]
                # if dev_top1_recall >= best_dev_top1_recall:
                #     best_dev_top1_recall = dev_top1_recall
                #     tab=0
                #     print(f'*** Saving model at {model_save_path}...')
                #     logging.info(f'*** Saving model at {model_save_path}...')
                #     torch.save(model, model_save_path)
                #     warn('You choose model checkpoint by top1 recall. Check if it IS expected.')
                if dev_auc > best_dev_auc:
                    best_dev_auc = dev_auc
                    tab = 0
                    print(f'*** Saving model at {model_save_path}...')
                    logging.info(f'*** Saving model at {model_save_path}...')
                    torch.save(model, model_save_path)
                else:
                    tab += 1

                # if tab > 10 and args.early_stop:
                #     print(f'*** Early stop')
                #     # 训练集损失
                #     plt.subplot(2, 2, 1)
                #     plt.plot(range(len(train_loss_list)), train_loss_list, color='Red')
                #     plt.xlabel('Step')
                #     plt.ylabel('Point-wise Loss')
                #     # 验证集损失
                #     plt.subplot(2, 2, 2)
                #     plt.plot(range(len(dev_loss_list)), dev_loss_list, color='Red')
                #     plt.plot(range(len(test_loss_list)), test_loss_list, color='Blue')
                #     plt.xlabel('Step')
                #     plt.ylabel('AUC')
                #     plt.legend(['Dev', 'Test'])
                #     # 验证集和测试集mrr分数
                #     plt.subplot(2, 2 ,3)
                #     plt.plot(range(len(dev_mrr_list)), dev_mrr_list, color='Red')
                #     plt.plot(range(len(test_mrr_list)), test_mrr_list, color='Blue')
                #     plt.title('MRR@10 curve')
                #     plt.xlabel('Step')
                #     plt.ylabel('MRR@10')
                #     plt.legend(['Dev', 'Test'])
                #     # 验证集和测试集pearson系数
                #     plt.subplot(2, 2, 4)
                #     plt.plot(range(len(dev_pearson_corr_list)), dev_pearson_corr_list, color='Red')
                #     plt.plot(range(len(test_pearson_corr_list)), test_pearson_corr_list, color='Blue')
                #     plt.title('Pearson correlation curve')
                #     plt.xlabel('Step')
                #     plt.ylabel('Pearson correlation')
                #     plt.legend(['Dev', 'Test'])
                    
                #     plt.tight_layout()
                #     plt.savefig(os.path.join(model_save_dir, 'loss_curvs_early-stop.png'))
                #     exit()        
        scheduler.step()
        # print(f'*** Saving model at {model_save_path+"-train"}...')
        # torch.save(model, model_save_path + f'-train-{e}')
    plt.figure(figsize=(4 * 2, 4 * 1))
    # 训练集损失
    plt.subplot(1, 2, 1)
    plt.plot(range(len(train_loss_list)), train_loss_list, color='Red')
    plt.xlabel('Epoch')
    plt.ylabel('Point-wise Loss')
    # 训练集AUC
    plt.subplot(1, 2, 2)
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    # 验证集和测试集AUC分数
    plt.plot(range(len(train_auc_list)), train_auc_list, color='Green')
    plt.plot(range(len(dev_auc_list)), dev_auc_list, color='Red')
    plt.plot(range(len(test_auc_list)), test_auc_list, color='Blue')
    plt.legend(['Train', 'Dev', 'Test'])
    plt.title('AUC (Train/Dev/Test)')
    plt.tight_layout()
    plt.savefig(os.path.join(model_save_dir, 'loss_curvs.png'))

if __name__ == '__main__':
    main()
    