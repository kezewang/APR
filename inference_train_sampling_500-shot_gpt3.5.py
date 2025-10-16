import os
import json
import argparse
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import (
    GPTJForCausalLM, 
    AutoModelForCausalLM,
    AutoTokenizer, 
)
from typing import Optional, List
from utils.seed import seed_everything
from random import shuffle
from utils.prompt import generate_prompt, clean_output
from utils.data import make_batch, get_examplar_dict
from warnings import warn
from utils.gpt_tool import gpt_prompts_enumeration



# EOSequence token
FS_EOS_TOKEN = '\n###\n'

# Model dictionary
MODEL_DICT = {
    'gpt2': 'models/pretrained_lms/gpt2/',
    'gpt2-medium': 'models/pretrained_lms/gpt2_medium/', 
    'gpt2-large': 'models/pretrained_lms/gpt2_large/', 
    'gpt2-xl': 'models/pretrained_lms/gpt2_xl/', 
    'EleutherAI/gpt-neo-1.3B': 'models/pretrained_lms/gptneo_1.3B/',
    'EleutherAI/gpt-neo-2.7B': 'models/pretrained_lms/gptneo_2.7B/',
    'EleutherAI/gpt-j-6B': 'models/pretrained_lms/gptj_6B/',
    'gpt3.5': 'gpt3.5'
}

# Dataset dictionary
from utils.prompt import DATASET_DICT, run_inference

import pandas as pd

def main():
    parser = argparse.ArgumentParser()

    # Parser arguments
    parser.add_argument('--model', type=str, default='gpt2-xl', choices=MODEL_DICT.keys())

    parser.add_argument('--mapping_path', type=str, default='archive/template_test/fixed/prompts_labels_mapping')
    
    parser.add_argument('--dataset_dir', type=str, default='archive/dataset')
    parser.add_argument('--dataset', type=str, default='yelp', choices=DATASET_DICT.keys())
    parser.add_argument('--clean_data', type=bool, default=True)
    parser.add_argument('--orig_style', type=str, default='positive')
    
    parser.add_argument('--mapping_name', type=str, default='fixed')
    parser.add_argument('--k_samples', type=int, default=1)
    parser.add_argument('--num_examplars', type=int, default=4)

    parser.add_argument('--batch_size', type=int, default=16)

    parser.add_argument('--train_sampling', type=int, default=1000)
    parser.add_argument('--dev_sampling', type=int, default=500)
    parser.add_argument('--sampling_start_idx', type=int, default=0)

    parser.add_argument('--lower_output', type=bool, default=False)

    parser.add_argument('--data_file', type=str,)
    parser.add_argument('--results_dir', type=str, default='outputs')

    parser.add_argument('--num_threads', type=int, default=20)
    parser.add_argument('--key_pool_path', type=str, default=None)


    args = parser.parse_args()

    # 设置种子
    seed_everything()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model和Tokenizer加载
    ### Model
    model_name = args.model
    model_path = MODEL_DICT[model_name]
    print('*** Loading model...')
    if model_name == 'gpt3.5':
        print('*** Loading GPT-3.5 Model')
        model = None
        tokenizer = None
    elif model_name == 'EleutherAI/gpt-j-6B':
        model = GPTJForCausalLM.from_pretrained(
            model_path, 
            revision="float16", 
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).eval().to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path).eval().to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
    
    if 'gpt2' in model_name:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
        model.generation_config.pad_token_id = model.generation_config.eos_token_id

    # 任务相关参数设置
    ### max sequence length
    num_examplars = args.num_examplars
    max_model_token_length = 256 if args.num_examplars == 0 else 512
    
    ### 加载数据集信息
    dataset_info = DATASET_DICT[args.dataset]
    
    ### 设置数据集路径：datadir / dataset_name
    dataset_name = f'{args.dataset}_clean' if args.clean_data else args.dataset
    data_dir = os.path.join(args.dataset_dir, dataset_name)

    ### 设置大小写
    lower_output=args.lower_output
    warn(f'You choose "lower_output=={lower_output}" Check if it is EXPECTED when handling {dataset_name}.')

    ### 加载所有prompt组合
    all_prompts_combinations = None
    mapping_path = args.mapping_path
    with open(mapping_path, 'r', encoding='utf-8') as f:
        all_prompts_combinations = json.load(f)

    ### 设置结果保存路径： dataset_name | model_name | setting | 
    mapping_name = args.mapping_name
    assert mapping_name in mapping_path, "mapping_name should be in mapping_path"
    results_dir = os.path.join(args.results_dir, f'{dataset_name}/{model_name}/{args.num_examplars}_shot_{args.k_samples}_samples/{mapping_name}/')
    if os.path.exists(results_dir) is False:
        os.makedirs(results_dir)

    orig_style = args.orig_style
    print('*** Loading the dataset...')
    dataset_path = os.path.join(data_dir, args.data_file)
    data = open(dataset_path, 'r').readlines()
    print(f'*** The dataset {dataset_path} is loaded.')
    
    # Target style
    opp_style = dataset_info['from_to'][orig_style]

    # Examplers
    examplar_dict =None
    if args.num_examplars > 0:
        examplar_list = dataset_info['examples'][:args.num_examplars]
        examplar_dict = get_examplar_dict(examplar_list=examplar_list)

    print(f'*** original styles: {orig_style}   target styles: {opp_style}')
    # Save path
    if 'train' in args.dataset:
        save_path = os.path.join(results_dir, f'{model_name}_{orig_style}_start-idx-{args.sampling_start_idx}_end-idx-{args.sampling_start_idx + args.train_sampling}.jsonl')
    elif 'dev' in args.dataset:
        save_path = os.path.join(results_dir, f'{model_name}_{orig_style}_start-idx-{args.sampling_start_idx}_end-idx-{args.sampling_start_idx + args.dev_sampling}.jsonl')

    print(f'save path: {save_path}')
    if Path(save_path).is_file() and len(Path(save_path).read_text().splitlines()) > 0:
        print(f'Skipping because it already contains lines: {save_path}')
        # continue
        exit()
    
    if model_name == 'gpt3.5':
        gpt_prompts_enumeration(
            data_path=dataset_path,
            mapping_path=mapping_path,
            tgt_style=opp_style,
            num_threads=args.num_threads,
            lower_output=lower_output,
            output_path=save_path,
            examplar_dict=examplar_dict,
            key_pool_path=args.key_pool_path,
            k_samples=args.k_samples
        )
    else:
        run_inference(
            model=model, 
            tokenizer=tokenizer,
            data=data, 
            k_samples=args.k_samples,
            orig_style=orig_style,
            opp_style=opp_style,
            save_path=save_path,
            num_examplars=num_examplars,
            max_model_token_length=max_model_token_length,
            batch_size=args.batch_size,
            device=device,
            all_prompts_combinations=all_prompts_combinations,
            examplar_list=examplar_list,
            lower_output=lower_output
            )

if __name__ == '__main__':
    main()