import os
import sys
import torch
from transformers import(
    RobertaTokenizer,
    AutoTokenizer,
    RobertaForSequenceClassification,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    AutoConfig,
    PreTrainedModel,
)
from tqdm import tqdm
from seed import seed_everything
from random import shuffle
import argparse
import logging

CUDA_DEVICES = 'cuda'
model_name_or_path = 'models/pretrained_lms/roberta-large'

DATASET = [
    'amazon_clean',
    'yelp_clean',
    'shakespeare_clean',
    'gyafc_clean'
]

DATA_PATH_0_DICT = {
    "amazon_clean": {
        "train": 'archive/dataset/amazon_train_clean/negative_100_input_seed-0.txt',
        "dev": 'archive/dataset/amazon_dev_clean/negative_100_input_seed-0.txt',
        "test": 'archive/dataset/amazon_clean/gt_negative_input.txt'
    },
    "yelp_clean": {
        "train": 'archive/dataset/yelp_train_clean/negative_100_input_seed-0.txt',
        "dev": 'archive/dataset/yelp_dev_clean/negative_100_input_seed-0.txt',
        "test": 'archive/dataset/yelp_clean/gt_negative_input.txt'
    },
    "shakespeare_clean": {
        "train": 'archive/dataset/shakespeare_train_clean/modern_100_input_seed-0.txt',
        "dev": 'archive/dataset/shakespeare_dev_clean/modern_100_input_seed-0.txt',
        "test": 'archive/dataset/shakespeare_clean/gt_Shakespearean_output.txt'
    },
    "gyafc_clean": {
        "train": 'archive/dataset/gyafc_train_clean/formal_input_lower.txt',
        "dev": 'archive/dataset/gyafc_dev_clean/formal_input_lower.txt',
        "test": 'archive/dataset/gyafc_clean/gt_formal_input_lower.txt'
    }
}

DATA_PATH_1_DICT = {
    "amazon_clean": {
        "train": 'archive/dataset/amazon_train_clean/positive_100_input_seed-0.txt',
        "dev": 'archive/dataset/amazon_dev_clean/positive_100_input_seed-0.txt',
        "test": 'archive/dataset/amazon_clean/gt_positive_input.txt'
    },
    "yelp_clean": {
        "train": 'archive/dataset/yelp_train_clean/positive_100_input_seed-0.txt',
        "dev": 'archive/dataset/yelp_dev_clean/positive_100_input_seed-0.txt',
        "test": 'archive/dataset/yelp_clean/gt_positive_input.txt'
    },
    "shakespeare_clean": {
        "train": 'archive/dataset/shakespeare_train_clean/Shakespearean_100_input_seed-0.txt',
        "dev": 'archive/dataset/shakespeare_dev_clean/Shakespearean_100_input_seed-0.txt',
        "test": 'archive/dataset/shakespeare_clean/gt_Shakespearean_input.txt'
    },
    "gyafc_clean": {
        "train": 'archive/dataset/gyafc_train_clean/informal_input_lower.txt',
        "dev": 'archive/dataset/gyafc_dev_clean/informal_input_lower.txt',
        "test": 'archive/dataset/gyafc_clean/gt_informal_input_lower.txt'
    }
}

def make_batch(data, batch_size):
    batch_data = []
    for i in range(0, len(data), batch_size):
        if i + batch_size >= len(data):
            batch_data.append(data[i:])
        else:
            batch_data.append(data[i:i+batch_size])
    return batch_data

with torch.no_grad():
    def evaluate(data, model, tokenizer, eval_batch_size, device):
        data_batch = make_batch(data=data, batch_size=eval_batch_size)
        # import pdb
        # pdb.set_trace()
        model.eval()
        loss = 0.
        true_nums = 0
        for samples in data_batch:
            x = [sample[0] for sample in samples]
            y = [sample[1] for sample in samples]
            x_tokenized = tokenizer(x, padding='longest', truncation=True, max_length=65, return_tensors='pt').to(device)
            input_ids, attention_mask = x_tokenized.input_ids, x_tokenized.attention_mask
            label = torch.tensor(y, dtype=torch.long).to(device)
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=label
            )
            
            loss += output.loss.detach().clone().cpu()
            logits = output.logits.detach().clone().cpu()
            probs = torch.softmax(logits, dim=-1)
            for prob, l in zip(probs, y):
                if prob[l] > 0.5:
                    true_nums += 1
        loss = (loss / len(data_batch))
        acc = (true_nums / len(data))
        return loss, acc    

def save(save_dir, model):
    assert isinstance(model, PreTrainedModel), "Model should be 'PreTRainedModel'"
    model.save_pretrained(save_dir)
    print(f'***Saving model to {save_dir}')
    logging.info(f'***Saving model to {save_dir}')
    

def main():
    seed_everything()


    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='amazon_clean', choices=DATASET)
    parser.add_argument('--model_name_or_path', type=str, default='models/pretrained_lms/roberta-large')
    parser.add_argument('--model_save_dir', type=str, default='models/trained_classifier')
    parser.add_argument('--batch_size', type=int , default=64)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--eval_step', type=int, default=1000)
    parser.add_argument('--eval_batch_size', type=int)
    parser.add_argument('--debug', type=int, default=None)
    
    args = parser.parse_args()

    # 加载模型
    device = torch.device(CUDA_DEVICES if torch.cuda.is_available() else 'cpu')
    model_name_or_path = args.model_name_or_path
    config = AutoConfig.from_pretrained(model_name_or_path)
    config.num_labels = 2 
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, config=config).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path) 

    # 模型保存路径
    model_save_dir = os.path.join(args.model_save_dir, args.dataset, 'lr-' + str(args.lr))
    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)
    
    # 设置训练日志
    logging.basicConfig(
        filename=os.path.join(model_save_dir, 'train.log'),
        level=logging.INFO
    )

    print(f'*** Dataset: {args.dataset}')
    logging.info(f'*** Dataset: {args.dataset}')
        
    # 训练超参数
    lr = args.lr
    batch_size = args.batch_size
    epochs = args.epochs
    eval_step = args.eval_step
    print(f'*** Learning rate: {lr} | batch size: {batch_size}')
    logging.info(f'*** Learning rate: {lr} | batch size: {batch_size}')

    # 加载数据集
    dataset = args.dataset
    ### train
    train_data = [] # [[text1, label1], [text2, label1], ...]
    with open(DATA_PATH_0_DICT[dataset]["train"], 'r', encoding='utf-8') as f:
        for line in f.readlines():
            train_data.append([line.replace('\n', ''), 0])
    with open(DATA_PATH_1_DICT[dataset]["train"], 'r', encoding='utf-8') as f:
        for line in f.readlines():
            train_data.append([line.replace('\n', ''), 1])
    shuffle(train_data)
    if args.debug is not None:
        train_data = train_data[:args.debug]

    ### dev
    dev_data = []
    with open(DATA_PATH_0_DICT[dataset]["dev"], 'r', encoding='utf-8') as f:
        for line in f.readlines():
            dev_data.append([line.replace('\n', ''), 0])
    with open(DATA_PATH_1_DICT[dataset]["dev"], 'r', encoding='utf-8') as f:
        for line in f.readlines():
            dev_data.append([line.replace('\n', ''), 1])
    if args.debug is not None:
        dev_data = dev_data[:args.debug]


    ### test
    test_data = []
    with open(DATA_PATH_0_DICT[dataset]["test"], 'r', encoding='utf-8') as f:
        for line in f.readlines():
            test_data.append([line.replace('\n', ''), 0])
    with open(DATA_PATH_1_DICT[dataset]["test"], 'r', encoding='utf-8') as f:
        for line in f.readlines():
            test_data.append([line.replace('\n', ''), 1])
    
    if args.debug is not None:
        test_data = test_data[:args.debug]

    batch_train_data = make_batch(train_data, batch_size)

    # 训练配置
    total_traning_steps = epochs * len(batch_train_data)
    optim_parameters = filter(lambda x: x.requires_grad, model.parameters())
    ### 优化器
    # optimizer = torch.optim.Adam(optim_parameters, betas=(0.9, 0.98), eps=1e-06, lr=lr, weight_decay=0.0001)
    optimizer = torch.optim.Adam(optim_parameters, betas=(0.9, 0.98), eps=1e-06, lr=lr,) # weight_decay=0.001)
    ### 学习率策略
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0.0*total_traning_steps, num_training_steps=epochs)
    # scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0.1*total_traning_steps, num_training_steps=total_traning_steps)

    # 训练循环
    dev_loss = 1000.
    dev_acc = 0.
    tab = 0
    for e in range(epochs):
        pbar = tqdm(batch_train_data, desc=f'Traing epoch{e}')
        step = 0
        for batch in pbar:
            model.train()
            x = [data[0] for data in batch]
            y = torch.tensor([data[1] for data in batch], dtype=torch.long).to(device)
            optimizer.zero_grad()
            if 'shakespeare' in dataset:
                input_tokenized = tokenizer(x, padding=True, truncation=True, max_length=65, return_tensors='pt').to(device)
            else:
                input_tokenized = tokenizer(x, padding='longest', return_tensors='pt').to(device)
            input_ids, attention_mask = input_tokenized.input_ids, input_tokenized.attention_mask
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=y) # input_ids, attention_mask, labels 
            # 计算精确率
            logits = output.logits.detach().clone().cpu()
            probs = torch.softmax(logits, dim=-1)
            true_nums = 0
            for prob, label in zip(probs, y):
                if prob[label] > 0.5:
                    true_nums += 1
            acc = float(true_nums) / len(batch)
            
            # 交叉熵损失
            loss = output.loss

            loss.backward()
            optimizer.step()
            # scheduler.step()
            step += 1
            pbar.set_postfix({"lr": '{:e}'.format(scheduler.get_last_lr()[0]), "acc": '{:.2%}'.format(acc), "loss": '{:.4f}'.format(loss)})

            # 验证
            if ((step) % eval_step) == 0:
                ### Evaluation
                cur_dev_loss, cur_dev_acc = evaluate(
                    data=dev_data,
                    model=model,
                    tokenizer=tokenizer,
                    eval_batch_size=args.eval_batch_size,
                    device=device
                )
                _, cur_test_acc = evaluate(
                    data=test_data,
                    model=model,
                    tokenizer=tokenizer,
                    eval_batch_size=args.eval_batch_size,
                    device=device,
                )
                print('***epoch:{} | step:{} | dev_loss:{:.4f} | dev_acc:{:.2%} | test_acc:{:.2%}'.format(e, step, cur_dev_loss, cur_dev_acc, cur_test_acc))
                logging.info('***epoch:{} | step:{} | dev_loss:{:.4f} | dev_acc:{:.2%} | test_acc:{:.2%}'.format(e, step, cur_dev_loss, cur_dev_acc, cur_test_acc))
                # if cur_dev_loss < dev_loss:
                #     tab = 0
                #     dev_loss = cur_dev_loss
                #     save(
                #         save_dir=model_save_dir,
                #         model=model,
                #     )
                if cur_dev_acc > dev_acc:
                    tab = 0
                    dev_acc = cur_dev_acc
                    save(
                        save_dir=model_save_dir,
                        model=model,
                    )
                else:
                    tab += 1
                
                if tab > 5: # tab > 10 全量数据
                    exit()
        scheduler.step()




if __name__ == '__main__':
    main()