import os
import json
import torch
from utils.seed import seed_everything
from transformers import (
    GPTJForCausalLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline
)
from tqdm import tqdm
import os
import argparse
from utils.prompt import get_label_prompt_dict, clean_output, get_matched_prompt, DATASET_DICT, get_matched_prompt_by_thresholds
from utils.data import make_batch, DataLoader
import random
from get_label import Score
from utils.metric import get_point_wise_thresholds_by_f_measure
from warnings import warn
from utils.gpt_tool import gpt_matched_prompts_enumeration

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

DELIMITER_DICT = {
    'curly_bracket': ('{', '}'),
    'square_bracket': ('[', ']'),
    'angle_bracket': ('<', '>'),
    'parentheses': ('(', ')'),
    'quotes': ('"', '"'),
    'dashes': ('--', '--'),
    'triple_angle_bracket': ('<<<', '>>>'),
    'bracket_quote': ('> "', '"'),  # to emulate blockquotes in markdown
    'asterisk_quote': ('* "', '"'),  # to emulate a bullet point in markdown
    'double_curly_bracket': ('{{', '}}'),  # to emulate a bullet point in markdown
}


if __name__ == "__main__":
    # load data
    # load classifier
    parser = argparse.ArgumentParser()
    parser.add_argument('--all_scores_data_path', type=str)
    
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--dev_all_scores_data_path', type=str)
    parser.add_argument('--match_by_thresholds', type=str, default=None)
    parser.add_argument('--topk_pos', type=int)

    parser.add_argument("--mapping_path", type=str, default="archive/template_train/train_v2/prompts_labels_mapping")

    parser.add_argument("--src_style", type=str, default='positive')
    parser.add_argument("--tgt_style", type=str, default='negative')

    parser.add_argument('--match_model_path', type=str, default="models/prompt_match/yelp_trian_clean_train_v2_start-idx-0_end-idx-10000/textcnn/positive/sep_regression/pytorch_model.bin" )
    parser.add_argument('--match_tokenizer_path', type=str, default="models/pretrained_lms/bert_base_cased")
    parser.add_argument('--match_model_type', type=str, default='interaction')
    parser.add_argument('--match_train_mode', type=str, default=None)
    parser.add_argument('--match_top_k', type=int, default=1)
    parser.add_argument('--random_top_k', type=int, default=-1)


    parser.add_argument('--model', type=str, default='gpt2-xl', choices=MODEL_DICT.keys())
    parser.add_argument("--k_samples", type=int, default=1)
    parser.add_argument("--num_examplars", type=int, default=0)

    parser.add_argument("--batch_size", type=int, default=16)

    parser.add_argument("--save_dir", type=str, default="models/prompt_match/yelp_trian_clean_train_v2_start-idx-0_end-idx-10000/textcnn/positive/sep_regression/0_shot_1_samples/random-top-5")
    parser.add_argument("--save_file", type=str, default='gpt2-xl_positive.jsonl')

    parser.add_argument('--matched_prompt_save_dir', type=str)

    parser.add_argument('--lower_output', type=bool, default=False)
    parser.add_argument('--sample_selection', type=int, default=1)

    parser.add_argument('--seed', type=int, default=1029)
    parser.add_argument('--key_pool_path', type=str, default=None)
    parser.add_argument('--failed_data_path', type=str, default=None)
    parser.add_argument('--result_data_path', type=str, default=None)
    args = parser.parse_args()

    # 固定随机种子
    print(f'*** Seed: {args.seed}')
    seed_everything(seed=args.seed)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    
    

    # 风格和delimiter
    src_style = args.src_style
    tgt_style = args.tgt_style

    # label-prompt mapping
    label_prompt_dict = get_label_prompt_dict(
        mapping_path=args.mapping_path,
        tgt_style=tgt_style,
        is_format=False
    )
    
    print(f'*** Dataset: {args.dataset}')
    print('*** Runing "get_matched_prompt"...')

    # 模型
    ### prompt match model
    match_model = torch.load(args.match_model_path).eval().to(device)
    match_tokenizer = AutoTokenizer.from_pretrained(args.match_tokenizer_path)
    if 'gpt' in args.match_tokenizer_path:
        match_tokenizer.padding_side = 'left'
        match_tokenizer.pad_token = match_tokenizer.eos_token
        match_model.score_function.llm.generation_config.pad_token_id = match_model.score_function.llm.generation_config.eos_token_id

    examplar_list = []
    if args.num_examplars > 0:
        examplar_list = DATASET_DICT[args.dataset]['examples']
        
    if args.match_by_thresholds is not None:
        warn('You choose match prompts by `thresholds`, Check if it is EXPECTED')
        dev_dataloaer = DataLoader(scores_data_path=args.dev_all_scores_data_path, label_prompt_dict=label_prompt_dict, src_style=src_style, tgt_style=tgt_style, examplar_list=examplar_list)
        class_thresholds = get_point_wise_thresholds_by_f_measure(
            model=match_model,
            tokenizer=match_tokenizer,
            data_df=dev_dataloaer.data_df_with_label_score,
            device=device,
            beta=1.,
            topk_pos=args.topk_pos
        )
        matched_prompt_data, matched_label_data, ref_text_data, delimiter_data, batch_size = get_matched_prompt_by_thresholds(
            model=match_model,
            tokenizer=match_tokenizer,
            all_score_data_path=args.all_scores_data_path,
            label_prompt_dict=label_prompt_dict,
            thresholds=class_thresholds,
            examplar_list=examplar_list,
            device=device
        )
    else:
        warn('You choose match prompts by `Top-k`, Check if it is EXPECTED')
        matched_prompt_data, matched_label_data, ref_text_data, delimiter_data = get_matched_prompt(
            model=match_model,
            tokenizer=match_tokenizer,
            all_score_data_path=args.all_scores_data_path,
            label_prompt_dict=label_prompt_dict,
            device=device,
            topk=args.match_top_k,
            random_topk=args.random_top_k,
            examplar_list=examplar_list
        )
        batch_size = args.batch_size

    # print(matched_prompt_data[:3])
    # print(matched_label_data[250:300])
    # exit()
    

    # inference GPT
    match_model.cpu()
    torch.cuda.empty_cache()
    
    print(f'*** Sample Collection: {args.sample_selection}')
    # 
    gpt_matched_prompts_enumeration(
        matched_prompt_data=matched_prompt_data,
        ref_text_data=ref_text_data,
        matched_label_data=matched_label_data,
        delimiter_data=delimiter_data,
        # num_threads=5,
        num_threads=30,
        num_label=len(label_prompt_dict.keys()),
        lower_output=args.lower_output,
        output_path=os.path.join(args.save_dir, args.save_file),
        topk=max(args.match_top_k, args.random_top_k),
        key_pool_path=args.key_pool_path,
        failed_data_path=args.failed_data_path,
        result_data_path=args.result_data_path,
        k_samples=args.sample_selection
    )
    # ### GPT model
    # model_name = args.model
    # model_path = MODEL_DICT[model_name]
    # print('*** Loading model...')
    # if model_name == 'EleutherAI/gpt-j-6B':
    #     model = GPTJForCausalLM.from_pretrained(
    #         model_path,
    #         revision="float16", # ???
    #         low_cpu_mem_usage=True, # ??? 
    #     ).eval().to(device)
    #     tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
    # else:
    #     model = AutoModelForCausalLM.from_pretrained(model_path).eval().to(device)
    #     tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')

    # # tokenizer = AutoTokenizer.from_pretrained(model_path, pad_token='<|endoftext|>')
    # # generator = pipeline("text-generation",
    # #                         model=model_path,
    # #                         tokenizer=tokenizer,
    # #                         device=0)


    # if 'gpt2' in model_name:
    #     tokenizer.pad_token = tokenizer.eos_token
    #     model.config.pad_token_id = model.config.eos_token_id
    #     model.generation_config.pad_token_id = model.generation_config.eos_token_id

    # if not os.path.exists(args.save_dir):
    #     os.makedirs(args.save_dir)
    # save_path = os.path.join(args.save_dir, args.save_file)
    # with open(save_path, 'w', encoding='utf-8') as f:
    #     pass
    
    # sample_selection = args.sample_selection
    # num_examplars = args.num_examplars
    # max_model_token_length = 256 if args.num_examplars == 0 else 512
    # lower_output=args.lower_output
    # warn(f'You choose "lower_output=={lower_output}" Check if it is EXPECTED when handling {args.dataset}.')


    # generated_outputs = []

    # matched_prompt_data_batchs = make_batch(data=matched_prompt_data, batch_size=args.batch_size)
    # matched_prompt_dlm_data_batchs = make_batch(data=delimiter_data, batch_size=args.batch_size)
    # input_text_data_topk_batches = make_batch(ref_text_data, args.batch_size)

    

    # print('*** Runing best matched prompt inference...')
    # pbar = tqdm(zip(matched_prompt_data_batchs, matched_prompt_dlm_data_batchs, input_text_data_topk_batches), total=len(matched_prompt_data_batchs), desc='Generating examples')
    # with torch.no_grad():
    #     for i, (matched_prompt_data_batch, matched_prompt_dlm_data_batch, input_text_data_topk_batch) in enumerate(pbar):
    #         batch_input = tokenizer(matched_prompt_data_batch, padding='longest', truncation=True, max_length=512, return_tensors='pt').to(device)
    #         input_ids, attention_mask = batch_input.input_ids, batch_input.attention_mask
            
    #         # hack: speed up generation
    #         src_input = tokenizer(input_text_data_topk_batch, padding='longest', truncation=True, max_length=512, return_tensors='pt').to(device)
    #         input_len = input_ids.shape[1]
    #         src_len = src_input.input_ids.shape[1]
    #         # max_generation_length = min(max_model_token_length, input_len + max(src_len*1.5, src_len + 10))

    #         model.generation_config.max_new_tokens = max(src_len*1.5, src_len + 10)

    #         generated_ids = model.generate(
    #             inputs=input_ids,
    #             attention_mask=attention_mask,
    #             do_sample=True,
    #             temperature=0.9,
    #             top_k=10,
    #             num_return_sequences=sample_selection,
    #             generation_config=model.generation_config,
    #         )

    #         generated_ids = generated_ids.reshape(len(matched_prompt_data_batch), sample_selection, -1)
    #         new_generated_ids = generated_ids[:, :, input_len:]
            
    #         for k in range(len(new_generated_ids)):
    #             samples = []
    #             for kk in range(sample_selection):
    #                 output = tokenizer.decode(new_generated_ids[k, kk])
    #                 output = clean_output(
    #                     output=output,
    #                     delim_left=matched_prompt_dlm_data_batch[k][0],
    #                     delim_right=matched_prompt_dlm_data_batch[k][1],
    #                     start_idx=(num_examplars+1)*2,
    #                     lower_output=lower_output
    #                 )
    #                 samples.append(output)
    #             generated_outputs.append(samples)

    #     #     outputs = generator(
    #     #         matched_prompt_data_batch[0],
    #     #         pad_token_id=tokenizer.pad_token_id,
    #     #         do_sample=True,
    #     #         max_new_tokens=max(src_len*1.5, src_len + 10),
    #     #         temperature=0.9,
    #     #         top_k=10,
    #     #         num_return_sequences=sample_selection,
    #     #         # Only return generated text, without the prompt
    #     #         return_full_text=False,
    #     #     )
    #     #     samples = []
    #     #     for k, output in enumerate(outputs):
    #     #         output = clean_output(
    #     #                 output=output['generated_text'],
    #     #                 delim_left=matched_prompt_dlm_data_batch[0][0],
    #     #                 delim_right=matched_prompt_dlm_data_batch[0][1],
    #     #                 lower_output=lower_output
    #     #             )
    #     #         samples.append(output)
    #     #     generated_outputs.append(samples)
    #     # import pdb
    #     # pdb.set_trace()
    #     if args.match_by_thresholds is not None:
    #         matched_prompt_data_topk_batches = make_batch(matched_prompt_data, batch_size)
    #         delimiter_data_topk_batches = make_batch(delimiter_data, batch_size)
    #         ref_text_data_topk_batches = make_batch(ref_text_data, batch_size)
    #         generated_outputs_topk_batches = make_batch(generated_outputs, batch_size)
    #     else:
    #         if args.random_top_k > 0:
    #             topk = args.random_top_k
    #         else:
    #             topk = args.match_top_k

    #         matched_prompt_data_topk_batches = make_batch(matched_prompt_data, topk)
    #         delimiter_data_topk_batches = make_batch(delimiter_data, topk)
    #         ref_text_data_topk_batches = make_batch(ref_text_data, topk)
    #         generated_outputs_topk_batches = make_batch(generated_outputs, topk)

    
    # print('*** Saving output...')
    # with open(save_path, 'w') as f:
    #     for k in range(len(ref_text_data_topk_batches)): # batch_generated_outputs: (bs, k_samples, seq_len)
    #         output_dict = dict()
    #         output_dict['text'] = ref_text_data_topk_batches[k][0].replace('\n', '')
    #         # output_dict['labels'] = [matched_label_data[k]]
    #         output_dict['generated_output'] = generated_outputs_topk_batches[k]
    #         print(json.dumps(output_dict), file=f)


    
    

    