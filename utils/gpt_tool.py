import sys
from utils.request_gpt import *
import json
from queue import Queue
import time
import threading
from utils.prompt import clean_output
from transformers import (
    AutoTokenizer
)
from concurrent.futures import ThreadPoolExecutor, as_completed



def get_gpt_output(data, lower_output, key_pool=None):
    '''Call gpt api and process output

    Args:
        data (`tuple[str, str, int, int]`): data tuple of "prompt sentence", "dilimiter", "order", "label"
        lower_output (`bool`): if it is `True`, output will be lower case
    Returns:
        output (`str`): output of gpt generation
        order (`int`): data order in source data list
        label (`int`): label of prompt
    '''
    content, (delim_left, delim_right) = data 
    messages = [{"role": "user", "content": content}]
    try:
        output = gpt_completions_for_prompt_with_token(messages=messages, extra="", key_pool=key_pool) # 调用GPT接口
        # output = gpt_completions_for_message(messages=messages, extra="")
        if output['role'] != "assistant":
            raise ValueError("role of the response should be 'assistant'.")
        output = output['content']
        output = clean_output(output=output, delim_left=delim_left, delim_right=delim_right, lower_output=lower_output)
    except Exception as e:
        print(f"gpt request failed for data {data}, {e}.")
        output = {
            'data': content,
            'delimiter': (delim_left, delim_right)
        }
    return output

def get_gpt_output_for_match(data, lower_output, key_pool=None):
    '''Call gpt api and process output

    Args:
        data (`tuple[str, str, int, int]`): data tuple of "prompt sentence", "dilimiter", "order", "label"
        lower_output (`bool`): if it is `True`, output will be lower case
    Returns:
        output (`str`): output of gpt generation
        order (`int`): data order in source data list
        label (`int`): label of prompt
    '''
    content, (delim_left, delim_right) = data 
    messages = [{"role": "user", "content": content}]
    try:
        output = gpt_completions_for_prompt_with_token_for_match(messages=messages, extra="", key_pool=key_pool) # 调用GPT接口
        # output = gpt_completions_for_message(messages=messages, extra="")
        if output['role'] != "assistant":
            raise ValueError("role of the response should be 'assistant'.")
        output = output['content']
        output = clean_output(output=output, delim_left=delim_left, delim_right=delim_right, lower_output=lower_output)
    except Exception as e:
        print(f"gpt request failed for data {data}, {e}.")
        output = {
            'data': content,
            'delimiter': (delim_left, delim_right)
        }
    return output


def get_gpt_output_for_rerank(data, lower_output, key_pool=None):
    '''Call gpt api and process output

    Args:
        data (`tuple[str, str, int, int]`): data tuple of "prompt sentence", "dilimiter", "order", "label"
        lower_output (`bool`): if it is `True`, output will be lower case
    Returns:
        output (`str`): output of gpt generation
        order (`int`): data order in source data list
        label (`int`): label of prompt
    '''
    content, (delim_left, delim_right), order, prompt_label = data 
    messages = [{"role": "user", "content": content}]
    try:
        output = gpt_completions_for_prompt_with_token_for_rerank(messages=messages, extra="", key_pool=key_pool) # 调用GPT接口
        # output = gpt_completions_for_message(messages=messages, extra="")
        if output['role'] != "assistant":
            raise ValueError("role of the response should be 'assistant'.")
        output = output['content']
        output = clean_output(output=output, delim_left=delim_left, delim_right=delim_right, lower_output=lower_output)
    except Exception as e:
        print(f"gpt request failed for data {data}, {e}.")
        output = {
            'data': content,
            'delimiter': (delim_left, delim_right)
        }
    return output, order, prompt_label


def singleprocess(q: Queue, output_q: Queue, failed_q: Queue, lower_output: bool, key_pool=None):
        count = 0
        while True:
            if q.empty():
                break
            if count == 1:
                break
            content, (delim_left, delim_right), order, prompt_label, sample_idx = q.get() # 取出输入队列中的输入
            result = get_gpt_output((content, (delim_left, delim_right)), lower_output, key_pool)
            if isinstance(result, dict):
                failed_q.put((result, order, prompt_label, sample_idx))
            else:
                output_q.put((result, order, prompt_label, sample_idx))
            count += 1
            print(count)
            print(f'*** Current number of sentence to be finished: {len(q.queue)}')
            print(f'*** Current number of finished sentence: {len(output_q.queue)}')
            print(f'*** Current number of failed sentence: {len(failed_q.queue)}')
            time.sleep(0.5)

def singleprocess_for_match(q: Queue, output_q: Queue, failed_q: Queue, lower_output: bool, key_pool=None):
        count = 0
        while True:
            if q.empty():
                break
            if count == 1:
                break
            content, (delim_left, delim_right), order, prompt_label, sample_idx = q.get() # 取出输入队列中的输入
            result = get_gpt_output_for_match((content, (delim_left, delim_right)), lower_output, key_pool)
            if isinstance(result, dict):
                failed_q.put((result, order, prompt_label, sample_idx))
            else:
                output_q.put((result, order, prompt_label,sample_idx))
            count += 1
            print(count)
            print(f'*** Current number of sentence to be finished: {len(q.queue)}')
            print(f'*** Current number of finished sentence: {len(output_q.queue)}')
            print(f'*** Current number of failed sentence: {len(failed_q.queue)}')
            time.sleep(0.5)

def singleprocess_for_rerank(q: Queue, output_q: Queue, failed_q: Queue, lower_output: bool, key_pool=None):
        count = 0
        while True:
            if q.empty():
                break
            if count == 1:
                break
            unit = q.get() # 取出输入队列中的输入
            result, order, prompt_label = get_gpt_output_for_rerank(unit, lower_output, key_pool)
            if isinstance(result, dict):
                failed_q.put((result, order, prompt_label))
            else:
                output_q.put((result, order, prompt_label))
            count += 1
            print(count)
            print(f'*** Current number of sentence to be finished: {len(q.queue)}')
            print(f'*** Current number of finished sentence: {len(output_q.queue)}')
            print(f'*** Current number of failed sentence: {len(failed_q.queue)}')
            time.sleep(0.1)

from utils.prompt import get_label_prompt_dict
from utils.data import format_prompt

'''
1.构造提示
2. LLM推理
3. 后处理
'''
def gpt_prompts_enumeration(data_path: str, mapping_path: str, tgt_style: str, num_threads: int, lower_output: bool, output_path: str, examplar_dict=None, key_pool_path=None, k_samples=1):
    '''
    Args:
        data_path (`str`): path of debug data

        mapping_path (`str`): path of label-prompt mapping
        
        tgt_style (`str`): target style

        num_threads (`int`): multi-threads number

        output_path (`str`): path to save output

        lower_output (`str`): if it is `True`, output will be lower case

        examplar_dict (`dict`): dict of examplars in prompt for few-shot
    '''
    # Read raw text
    print(f'*** Reading data from {data_path}...')
    raw_text = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            line = line.replace('\n', "")
            raw_text.append(line)
    
    print('*** Example raw text:')
    print(raw_text[:3])

    # 候选提示模板池
    print(f'*** Reading prompt template pool from {mapping_path}...')
    label_prompt_dict = get_label_prompt_dict(
        mapping_path=mapping_path,
        tgt_style=tgt_style,
        is_format=False,
    )

    # 形成提示
    print(f'*** Making prompts...')
    data_list = []
    for i, text in enumerate(raw_text):
        for label, prompt_dict in label_prompt_dict.items():
            data = format_prompt(
                text=text,
                prompt_dict=prompt_dict,
                examplar_dict=examplar_dict,
            )
            data_list.append([data, i, label])
    print(f'*** Example prompts:')
    print(data_list[:3])
    data_size = len(data_list) * k_samples

    # 结果队列
    result_q = Queue()

    # 错误队列
    failed_q = Queue()

    # 构造输入队列
    print(f'*** Preparing input queue...')
    q = Queue()
    for i, data in enumerate(data_list):
        for samples_idx in range(k_samples):
            d, order, prompt_label = tuple(data)
           
            delim = None
            if d[-1] == '{':
                delim = ('{', '}')
            elif d[-1] == '"':
                delim = ('"','"')
            else:
                raise ValueError('"delim" value error.')
            q.put((d, delim, order, prompt_label, samples_idx))
        
    origin_num_threads = num_threads

    # 当前剩余的处理数据和上一步剩余的处理数据
    LAST_REST_DATA_NUM = -1
    CUR_REST_DATA_NUM = data_size
    ACCEPTABLE_THRESHOLD = 50
    UNCHANGED_TIMES = 0

    while True:
        # 多线程调用
        # print(f'*** Starting multi-threads({num_threads})...')

        # singleprocess(q, result_q, failed_q, lower_output)
        # while True:
        threads = [threading.Thread(target=singleprocess, args=(q, result_q, failed_q, lower_output, read_key_pool(key_pool_path))) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # time.sleep(60)
        
        failed_result_list = list(failed_q.queue)

        LAST_REST_DATA_NUM = CUR_REST_DATA_NUM
        CUR_REST_DATA_NUM = data_size - len(result_q.queue)
        if CUR_REST_DATA_NUM == LAST_REST_DATA_NUM:
            UNCHANGED_TIMES += 1
        else:
            UNCHANGED_TIMES = 0
        
        if UNCHANGED_TIMES ==  ACCEPTABLE_THRESHOLD:
            time.sleep(120)
        elif UNCHANGED_TIMES > ACCEPTABLE_THRESHOLD:
            break

        if len(result_q.queue) == data_size: # 如果不存在错误
            break
        else: # 如果存在错误
            failed_q = Queue()
            for output, order, prompt_label, samples_idx in failed_result_list:
                data = output['data']
                delim = output['delimiter']
                q.put((data, delim, order, prompt_label, samples_idx))
                if origin_num_threads > len(q.queue):
                    num_threads = len(q.queue)
            time.sleep(5)
        
    if len(failed_q.queue) == 0 and len(q.queue) == 0 and len(result_q.queue) == data_size: # 数据全部处理完毕

        print(f'*** Processing gpt output...')
        result = []
        result_list = list(result_q.queue)

        # file_dir = os.path.dirname(output_path)
        # if not os.path.exists(file_dir):
        #     os.makedirs(file_dir)
        # print(f'*** Output will be save at {output_path}')
        # with open(output_path, 'w', encoding='utf-8') as f:
        #     for i, line in enumerate(result_list):
        #             print(line, file=f)
        # print(f'*** Failed data will be save at {file_dir}')
        # with open(os.path.join(file_dir, 'failed.txt'), 'w', encoding='utf-8') as f:
        #     for i, failed_data in enumerate(failed_data_list):
        #         print(failed_data, file=f)

        sorted_result = sorted(result_list, key=lambda x: (x[1], x[2], x[3]), reverse=False) # 分别按照order，label和sample_idx进行排序
        sorted_output = [s[0] for s in sorted_result]
        sorted_label = [s[2] for s in sorted_result]
        prompts_pool_size = len(label_prompt_dict.keys())
        genereted_output_list = [sorted_output[i:i+prompts_pool_size*k_samples] for i in range(0, len(sorted_result), prompts_pool_size*k_samples) ]
        prompt_labels_list = [sorted_label[i:i+prompts_pool_size*k_samples:k_samples] for i in range(0, len(sorted_label), prompts_pool_size*k_samples) ]
        ### 转换为可评测文件
        for text, generated_output, prompt_labels in zip(raw_text, genereted_output_list, prompt_labels_list):
            prompt_list = []
            for l in prompt_labels:
                prompt_list.append(format_prompt(
                        text=text,
                        prompt_dict=label_prompt_dict[l],
                        examplar_dict=examplar_dict,
                    ))
            
            result.append({"text": text, "prompts": prompt_list, "labels":prompt_labels, "generated_output": [[g] for g in generated_output]})
        
        file_dir = os.path.dirname(output_path)
        if not os.path.exists(file_dir):
            os.makedirs(file_dir)
        print(f'*** Output will be save at {output_path}')
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, line in enumerate(result):
                line = json.dumps(line)
                print(line, file=f)
        # print(f'*** Failed data will be save at {file_dir}')
        # with open(os.path.join(file_dir, 'failed.txt'), 'w', encoding='utf-8') as f:
        #     for i, failed_data in enumerate(failed_data_list):
        #         print(failed_data, file=f)
        time.sleep(90)
    else:
        print(f'*** Exist Failed data...')
        result = []
        result_list = list(result_q.queue)

        failed_data_list = list(failed_q.queue)

        file_dir = os.path.dirname(output_path)
        if not os.path.exists(file_dir):
            os.makedirs(file_dir)
        print(f'*** Output will be save at {output_path}')
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, line in enumerate(result_list):
                    print(line, file=f)
        print(f'*** Failed data will be save at {file_dir}')
        with open(os.path.join(file_dir, 'failed.txt'), 'w', encoding='utf-8') as f:
            for i, failed_data in enumerate(failed_data_list):
                print(failed_data, file=f)

        time.sleep(90)




def gpt_prompts_rerank(data_path: str, prompt_template: str, sample_nums: int, num_threads: int, lower_output: bool, output_path: str,  key_pool_path=None):
    '''
    Args:
        data_path (`str`): path of debug datat

        prompt_template (`str`): fixed prompt template
        
        sample_nums (`int`): number of sample for one prompt

        num_threads (`int`): multi-threads number

        output_path (`str`): path to save output

        lower_output (`str`): if it is `True`, output will be lower case
    '''
    # Read raw text
    print(f'*** Reading data from {data_path}...')
    raw_text = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            line = line.replace('\n', "")
            raw_text.append(line)
    
    print('*** Example raw text:')
    print(raw_text[:3])

    # 将文本添加到提示模板
    print(f'*** Making prompts...')
    data_list = []
    for i, text in enumerate(raw_text):
        for label in range(sample_nums):
            data = prompt_template.format_map(
                {'source_sentence': text}
            )
            data_list.append([data, i, label])
    print(f'*** Example prompts:')
    print(data_list[:3])

    data_size = len(data_list)

    # 结果队列
    result_q = Queue()

    # 错误队列
    failed_q = Queue()

    # 构造输入队列
    print(f'*** Preparing input queue...')
    q = Queue()
    for i, data in enumerate(data_list):
        data, order, prompt_label = data
        delim = None
        if data[-1] == '{':
            delim = ('{', '}')
        elif data[-1] == '"':
            delim = ('"','"')
        else:
            raise ValueError('"delim" value error.')
        q.put((data, delim, order, prompt_label))
    
    origin_num_threads = num_threads

    # 当前剩余的处理数据和上一步剩余的处理数据
    LAST_REST_DATA_NUM = -1
    CUR_REST_DATA_NUM = data_size
    ACCEPTABLE_THRESHOLD = 50
    UNCHANGED_TIMES = 0

    while True:
        # 多线程调用
        print(f'*** Starting multi-threads({num_threads})...')

        threads = [threading.Thread(target=singleprocess_for_rerank, args=(q, result_q, failed_q, lower_output, read_key_pool(key_pool_path))) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        failed_result_list = list(failed_q.queue)

        LAST_REST_DATA_NUM = CUR_REST_DATA_NUM
        CUR_REST_DATA_NUM = data_size - len(result_q.queue)
        if CUR_REST_DATA_NUM == LAST_REST_DATA_NUM:
            UNCHANGED_TIMES += 1
        else:
            UNCHANGED_TIMES = 0
        
        if UNCHANGED_TIMES ==  ACCEPTABLE_THRESHOLD:
            time.sleep(120)
        elif UNCHANGED_TIMES > ACCEPTABLE_THRESHOLD:
            break

        if len(result_q.queue) == data_size: # 如果不存在错误
            break
        else: # 如果存在错误
            failed_q = Queue()
            for output, order, prompt_label in failed_result_list:
                data = output['data']
                delim = output['delimiter']
                q.put((data, delim, order, prompt_label))
                if num_threads > len(q.queue):
                    num_threads = len(q.queue)
                else:
                    num_threads = origin_num_threads
                if len(q.queue) == 2500:
                    time.sleep(90) # 每跑2500个休息180s
            time.sleep(5)


    
    # 处理输出
    print(f'*** Processing gpt output...')
    result = []
    result_list = list(result_q.queue)
    sorted_result = sorted(result_list, key=lambda x: (x[1], x[2]), reverse=False) # 分别按照order和label进行排序
    sorted_output = [s[0] for s in sorted_result]
    sorted_label = [s[2] for s in sorted_result]
    genereted_output_list = [sorted_output[i:i+sample_nums] for i in range(0, len(sorted_result), sample_nums) ]
    prompt_labels_list = [sorted_label[i:i+sample_nums] for i in range(0, len(sorted_label), sample_nums) ]
    ### 转换为可评测文件
    for text, generated_output, prompt_labels in zip(raw_text, genereted_output_list, prompt_labels_list):
        prompt_list = []
        for l in range(sample_nums):
            prompt_list.append(prompt_template.format_map(
                {'source_sentence': text}))
        
        result.append({"text": text, "prompts": prompt_list, "labels":prompt_labels, "generated_output": [[g] for g in generated_output]})

    file_dir = os.path.dirname(output_path)
    if not os.path.exists(file_dir):
        os.makedirs(file_dir)
    print(f'*** Output will be save at {output_path}')
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in result:
            line = json.dumps(line)
            print(line, file=f)

def gpt_matched_prompts_enumeration(matched_prompt_data: str, ref_text_data: str, matched_label_data: str, delimiter_data:str, num_threads: int, num_label: int, lower_output: bool, output_path: str, examplar_dict=None, topk=5, key_pool_path=None, failed_data_path=None, result_data_path=None, k_samples=1):
    '''
    Args:
        
        tgt_style (`str`): target style

        num_threads (`int`): multi-threads number

        output_path (`str`): path to save output

        lower_output (`str`): if it is `True`, output will be lower case

        examplar_dict (`dict`): dict of examplars in prompt for few-shot
    '''
    # matched_prompt_data, delimiter_data, matched_label_data, ref_text_data = matched_prompt_data[:10], delimiter_data[:10], matched_label_data[:10], ref_text_data[:10]

    data_size = len(matched_prompt_data) * k_samples

    # 结果队列
    result_q = Queue()
    if result_data_path is not None:
        with open(result_data_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.replace('\n', '')
                r = eval(line)
                result_q.put(r)

    # 错误队列
    failed_q = Queue()

    # 构造输入队列
    print(f'*** Preparing input queue...')
    q = Queue()
    if failed_data_path is not None:
        with open(failed_data_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = line.replace('\n', '')
                r = eval(line)
                data = r[0]['data']
                delim_tuple = r[0]['delimiter']
                order = r[1]
                prompt_label = r[2]
                samples_idx = r[3]
                q.put((data, delim_tuple, order, prompt_label, samples_idx))
    else:
        for i, d in enumerate(zip(matched_prompt_data, delimiter_data, matched_label_data)):
            for samples_idx in range(k_samples):
                data, delim, prompt_label = d
                order = int(i / topk)
                q.put((data, tuple(delim), order, prompt_label, samples_idx))
    
    origin_num_threads = num_threads

    # 当前剩余的处理数据和上一步剩余的处理数据
    LAST_REST_DATA_NUM = -1
    CUR_REST_DATA_NUM = data_size
    ACCEPTABLE_THRESHOLD = 50
    UNCHANGED_TIMES = 0

    while True:
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(singleprocess_for_match, q, result_q, failed_q, lower_output, read_key_pool(key_pool_path)) for _ in range(num_threads)]
            
            # Wait for all threads to complete
            for future in as_completed(futures):
                try:
                    # If the function raised an exception, calling future.result() will raise the same exception
                    future.result()
                except Exception as e:
                    print(f"A thread raised an exception: {e}")
        
        failed_result_list = list(failed_q.queue)

        LAST_REST_DATA_NUM = CUR_REST_DATA_NUM
        CUR_REST_DATA_NUM = data_size - len(result_q.queue)
        if CUR_REST_DATA_NUM == LAST_REST_DATA_NUM:
            UNCHANGED_TIMES += 1
        else:
            UNCHANGED_TIMES = 0
        
        if UNCHANGED_TIMES ==  ACCEPTABLE_THRESHOLD:
            time.sleep(120)
        elif UNCHANGED_TIMES > ACCEPTABLE_THRESHOLD:
            break

        if len(result_q.queue) == data_size: # If there are no errors
            break
        else: # If there are errors
            failed_q = Queue()
            for output, order, prompt_label, samples_idx in failed_result_list:
                data = output['data']
                delim = output['delimiter']
                q.put((data, delim, order, prompt_label, samples_idx))
                if origin_num_threads > len(q.queue):
                    num_threads = len(q.queue)
        time.sleep(3)
        
    if len(failed_q.queue) == 0 and len(q.queue) == 0 and len(result_q.queue) == data_size:

        print(f'*** Processing gpt output...')
        result = []
        result_list = list(result_q.queue)


        sorted_result = sorted(result_list, key=lambda x: (x[1], x[2], x[3]), reverse=False) # 分别按照order，label和sample_idx进行排序
        sorted_output = [s[0] for s in sorted_result]
        match_topk = topk
        genereted_output_list = [sorted_output[i:i+match_topk*k_samples] for i in range(0, len(sorted_result), match_topk*k_samples) ]
        ### 转换为可评测文件
        for i in range(int(data_size / (match_topk * k_samples))):
            prompt_list = matched_prompt_data[i*match_topk:i*match_topk + match_topk]
            prompt_labels = [label.item() for label in matched_label_data[i*match_topk:i*match_topk + match_topk]]
            text = ref_text_data[i*match_topk]
            generated_output = genereted_output_list[i]
            
            result.append({"text": text, "prompts": prompt_list, "labels":prompt_labels, "generated_output": [[g] for g in generated_output]})
        
        file_dir = os.path.dirname(output_path)
        if not os.path.exists(file_dir):
            os.makedirs(file_dir)
        print(f'*** Output will be save at {output_path}')
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, line in enumerate(result):
                line = json.dumps(line)
                print(line, file=f)
        # print(f'*** Failed data will be save at {file_dir}')
        # with open(os.path.join(file_dir, 'failed.txt'), 'w', encoding='utf-8') as f:
        #     for i, failed_data in enumerate(failed_data_list):
        #         print(failed_data, file=f)
    else:
        print(f'*** Exist Failed data...')
        result = []
        result_list = list(result_q.queue)

        failed_data_list = list(failed_q.queue)

        file_dir = os.path.dirname(output_path)
        if not os.path.exists(file_dir):
            os.makedirs(file_dir)
        print(f'*** Output will be save at {output_path}')
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, line in enumerate(result_list):
                    print(line, file=f)
        print(f'*** Failed data will be save at {file_dir}')
        with open(os.path.join(file_dir, 'failed.txt'), 'w', encoding='utf-8') as f:
            for i, failed_data in enumerate(failed_data_list):
                print(failed_data, file=f)

        time.sleep(90)


def read_key_pool(key_pool_path: str):
    if os.path.exists(key_pool_path):
        key_pool = Queue()
    with open(key_pool_path, 'r') as f:
        gpt_keys = f.readlines()
        for line in gpt_keys:
            line = line.strip()
            key_pool.put(line)
    return key_pool
