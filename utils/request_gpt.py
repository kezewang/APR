# gpt
gpt_url = None
prompt_api = gpt_url + "v1/completions"
message_api = gpt_url + "v1/chat/completions"
# state_code
SUCCESS_CODE = 200
PARAMS_ERROR_CODE = 201
REQUEST_ERROR_CODE = 202
BUG_CODE = 203
FILTER_WORDS_CODE = 505 

from typing import Text, Tuple, List, Dict, Optional, Union, Any
import time
import os
from enum import Enum
from queue import Queue
from random import shuffle
import random
import requests
from loguru import logger

# from utils.MyException import PromptBaseException
# from config import REQUEST_ERROR_CODE

from loguru import logger
# from utils.MyException import PromptBaseException

DIR_PATH = os.path.abspath(os.path.dirname(__file__))
KEY_PATH = os.path.join(DIR_PATH, "key.txt")
if os.path.exists(KEY_PATH):
    GPT_KEY_POOL = Queue()
    with open(KEY_PATH, 'r') as f:
        gpt_keys = f.readlines()
        for line in gpt_keys:
            line = line.strip()
            GPT_KEY_POOL.put(line)
# print(len(GPT_KEY_POOL.queue))


def gpt_completions_for_prompt(prompt, cid="", model="text-davinci-003", extra=""):
    header = {'Content-Type': 'application/json',
              'Authorization': None}
    body = {"prompt": prompt, "model": model}
    logger.info(f"prompt:{prompt}")
    logger.info(f"model:{model}")
    if cid != "":
        body["cid"] = cid
    if extra != "":
        body["extra"] = extra
    answer = post(url=prompt_api, headers=header, body=body, timeout=3000)
    if answer["code"] == 505:
        pass
#         raise PromptBaseException(
#             code=FILTER_WORDS_CODE, message="结果错误:该结果存在敏感词")
    answer = answer["answer"]
    return answer


def gpt_completions_for_message(messages: list, model="gpt-3.5-turbo", extra: Union[Dict, Text] = ""):
    header = {'Content-Type': 'application/json',
              'Authorization': None}
    body = {"messages": messages, "model": model}
    logger.info(f"messages:{messages}")
    logger.info(f"model:{model}")
    if extra != "":
        body["extra"] = extra
    answer = post(url=message_api, headers=header, body=body, timeout=300)
    if answer["code"] == 505:
        # raise PromptBaseException(
        #     code=FILTER_WORDS_CODE, message="结果错误:该结果存在敏感词")
        print("结果错误:该结果存在敏感词")
    message = answer["choices"][0]["message"]
    return message


def post(url, body=None, headers=None, timeout=120):
    return request_method(url=url, timeout=timeout, method=Method.POST, params=body, headers=headers)


def get(url, timeout=120):
    return request_method(url, timeout, Method.GET, None)


class Method(Enum):
    POST = "post"
    GET = "get"


def request_method(url, timeout, method: Method, params, headers=None):
    logger.info(f"start request: {url}")
    sleep_time = 1
    exponential_base: float = 2,
    for i in range(10):
        try:
            if method == Method.GET:
                r = requests.get(url, timeout=timeout)
            else:
                r = requests.post(url, json=params,
                                  headers=headers, timeout=15)
                # r = requests.post(url, json=params,
                #                   headers=headers)
            
        except Exception as e:
            logger.error(e)
            sleep_time *= exponential_base * (1 + random.random())
            time.sleep(sleep_time)
            continue
        if r and r.status_code == 200:
            result = r.json()
            result["code"] = 200
            logger.info(f"request success: {url}")
            return result
        elif r and r.status_code == 505:
            logger.error(f"request error 505: {url}")
            return {"code": "505"}
        else:
            logger.error(f"request error {r.status_code}: {url}")
            logger.error(r)
            logger.error(headers['Authorization'])
            # time.sleep(sleep_time)
            continue
    logger.error(f"第三方接口异常:{url}")
#     raise PromptBaseException(code=REQUEST_ERROR_CODE, message=f"第三方接口异常：requests {url} error")

def gpt_completions_for_prompt_with_token(messages: list, model="gpt-3.5-turbo", extra: Union[Dict, Text] = "", key_pool=None):
    # shuffle queue
    shuffle(key_pool.queue)
    gpt_key = key_pool.get()
    print(f'*** Current key: {gpt_key}')
    try:
        header = {'Content-Type': 'application/json',
                    'Authorization': f'Bearer {gpt_key}'}
        body = {"messages": messages, "model": model, 'max_tokens': 120}
        logger.info(f"messages:{messages}")
        logger.info(f"model:{model}")
        if extra != "":
            body["extra"] = extra
        answer = post(url=message_api, headers=header, body=body, timeout=300)
        if answer["code"] == 505:
            # raise PromptBaseException(
            #     code=FILTER_WORDS_CODE, message="结果错误:该结果存在敏感词")
            print("结果错误:该结果存在敏感词")
        message = answer["choices"][0]["message"]
        key_pool.put(gpt_key)
        print(f'*** Current key pool size: {len(key_pool.queue)}')
        return message
    except Exception as e:
        key_pool.put(gpt_key)
        print(f'*** Current key pool size: {len(key_pool.queue)}')
        raise ValueError("gpt_completions_for_prompt_with_token request fail")

def gpt_completions_for_prompt_with_token_for_rerank(messages: list, model="gpt-3.5-turbo", extra: Union[Dict, Text] = "", key_pool=None):
    # shuffle queue
    shuffle(key_pool.queue)
    gpt_key = key_pool.get()
    print(f'*** Current key: {gpt_key}')
    try:
        header = {'Content-Type': 'application/json',
                    'Authorization': f'Bearer {gpt_key}'}
        body = {"messages": messages, "model": model, 'max_tokens': 80}
        logger.info(f"messages:{messages}")
        logger.info(f"model:{model}")
        if extra != "":
            body["extra"] = extra
        answer = post(url=None, headers=header, body=body, timeout=300)
        
        if answer["code"] == 505:
            # raise PromptBaseException(
            #     code=FILTER_WORDS_CODE, message="结果错误:该结果存在敏感词")
            print("结果错误:该结果存在敏感词")
        message = answer["choices"][0]["message"]
        key_pool.put(gpt_key)
        print(f'*** Current key pool size: {len(key_pool.queue)}')
        return message
    except Exception as e:
        key_pool.put(gpt_key)
        print(f'*** Current key pool size: {len(key_pool.queue)}')
        raise ValueError("gpt_completions_for_prompt_with_token request fail")

def gpt_completions_for_prompt_with_token_for_match(messages: list, model="gpt-3.5-turbo", extra: Union[Dict, Text] = "", key_pool=None):
    # shuffle queue
    shuffle(key_pool.queue)
    gpt_key = key_pool.get()
    print(f'*** Current key: {gpt_key}')
    try:
        header = {'Content-Type': 'application/json',
                    'Authorization': f'Bearer {gpt_key}'}
        body = {"messages": messages, "model": model, 'max_tokens': 80}
        logger.info(f"messages:{messages}")
        logger.info(f"model:{model}")
        if extra != "":
            body["extra"] = extra
        answer = post(url=None, headers=header, body=body, timeout=300)
        
        if answer["code"] == 505:
            # raise PromptBaseException(
            #     code=FILTER_WORDS_CODE, message="结果错误:该结果存在敏感词")
            print("结果错误:该结果存在敏感词")
        message = answer["choices"][0]["message"]
        key_pool.put(gpt_key)
        print(f'*** Current key pool size: {len(key_pool.queue)}')
        return message
    except Exception as e:
        key_pool.put(gpt_key)
        print(f'*** Current key pool size: {len(key_pool.queue)}')
        raise ValueError("gpt_completions_for_prompt_with_token request fail")




if __name__ == '__main__':
    print('start')