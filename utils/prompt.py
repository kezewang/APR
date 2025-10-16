import json
import torch
from utils.data import make_batch, get_examplar_dict, format_prompt
FS_EOS_TOKEN = '\n###\n'

def get_label_prompt_dict(mapping_path, tgt_style, is_format=True):
    '''Get label->prompt mapping dict in 'tgt_style'
    args:
        mapping_path: str. Path of 'prompts_labels_mapping'
        tgt_style: str. Target style
        if_filled_in. bool. If it is 'True', prompt will be formated.
    '''
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping_dict = json.load(fp=f)
        mapping_list = mapping_dict[tgt_style]
        label_prompt_dict = {}
        for mapping in mapping_list:
            label = mapping['label']
            # print(label)
            # exit()
            src_style_word = mapping['src_style_word']
            tgt_style_word = mapping['tgt_style_word']
            prompt_word = mapping['prompt_word']
            if is_format == False:
                label_prompt_dict[label] = mapping
                continue
            if 'delimiter_word' in mapping.keys():
                delim_left, delim_right = mapping['delimiter_word'][0], mapping['delimiter_word'][1]
                if 'source_style' in prompt_word:
                    prompt = prompt_word.format(
                        source_sentence=delim_left+delim_right,
                        source_style=src_style_word,
                        target_style=tgt_style_word,
                        delimiter=delim_left,
                    ).replace('$', '\n')
                else:
                    prompt = prompt_word.format(
                        source_sentence=delim_left+delim_right,
                        target_style=tgt_style_word,
                        delimiter=delim_left,
                    ).replace('$', '\n')
                label_prompt_dict[label] = prompt
            else:
                if 'source_style' in prompt_word:
                    prompt = prompt_word.format(
                        source_sentence='',
                        source_style=src_style_word,
                        target_style=tgt_style_word,
                    ).replace('$', '\n')
                else:
                    prompt = prompt_word.format(
                        source_sentence='',
                        target_style=tgt_style_word,
                    ).replace('$', '\n')
                label_prompt_dict[label] = prompt
    return label_prompt_dict


def generate_prompt_train_v4(text, template, source_style=None, target_style=None):
    '''Generate formatted prompt for train_v4
    args:
        template: [source_sentence, source_style, target_style, delim_left, delim_right, examplar_list]
    '''

    if 'source_style' not in template:
        # print(template)
        # print(target_style)
        return template.format(
            source_sentence=text,
            target_style=target_style,)
    else:
        return template.format(
            source_sentence=text,
            source_style=source_style,
            target_style=target_style,
        )

def generate_prompt_train_v5(text, template, examplar_list=None):
    '''Generate formatted prompt for train_v5

    Args:
        template: [source_sentence, source_style, target_style, delim_left, delim_right, examplar_list]
        examplar_list (`list of str`): few-shot examplar_list
    '''
    if (examplar_list == None) or (len(examplar_list) == 0):
        return template.format(
            source_sentence = text
        )
    if len(examplar_list) > 0:
        examplar_dict = get_examplar_dict(examplar_list)
        examplar_dict['source_sentence'] = text
        return template.format_map(examplar_dict)


def generate_prompt(text, template, source_style=None, target_style=None, delim_left=None, delim_right=None, examplar_list=[]):
    if 'source_style' not in template:
        if len(examplar_list) == 0:
            return template.format(
                source_sentence=delim_left + text + delim_right,
                target_style=target_style,
                delimiter=delim_left
            ).replace('$', '\n')
        else:
            prompt = ""
            for examplar in examplar_list:
                src_style, orig_text, tgt_style, rewritten_text = examplar
                prompt += template.format(
                source_sentence=delim_left + orig_text + delim_right,
                target_style=tgt_style,
                delimiter=delim_left + rewritten_text + delim_right + FS_EOS_TOKEN,
            ).replace('$', '\n')
            return prompt + template.format(
                source_sentence=delim_left + text + delim_right,
                target_style=target_style,
                delimiter=delim_left
            ).replace('$', '\n')
    else:
        if len(examplar_list) == 0:
            return template.format(
                source_sentence=delim_left + text + delim_right,
                source_style=source_style,
                target_style=target_style,
                delimiter=delim_left
            ).replace('$', '\n')
        else:
            prompt = ""
            for examplar in examplar_list:
                src_style, orig_text, tgt_style, rewritten_text = examplar
                prompt += template.format(
                source_sentence=delim_left + orig_text + delim_right,
                source_style=src_style,
                target_style=tgt_style,
                delimiter=delim_left + rewritten_text + delim_right + FS_EOS_TOKEN,
            ).replace('$', '\n')
            return prompt + template.format(
                source_sentence=delim_left + text + delim_right,
                source_style=source_style,
                target_style=target_style,
                delimiter=delim_left
            ).replace('$', '\n')
        
def clean_output(output, delim_left, delim_right, start_idx=2, lower_output=False):
    try:
        if delim_right not in output and delim_left not in output:
            output = output
        if delim_right in output:
            output = output.split(delim_right)[0]
            if delim_left in output:
                output = output.split(delim_left)[-1]       
        generated_output = postprocess_output(output, lower_output)
    except:
        print('***')
        print(output)
        print('***')
        import pdb
        pdb.set_trace()
    generated_output = generated_output.replace('\n', '')
    return generated_output

def postprocess_output(
        text: str,
        lower_outputs: bool
    ) -> str:
        try:
            end = text.index('.')
        except ValueError:
            end = len(text)
        try:
            end = min(end, text.index('!'))
        except ValueError:
            end = end
        try:
            end = min(end, text.index('?'))
        except ValueError:
            end = end

        text = text[:end+1].strip()
        if lower_outputs:
            text = text.lower()

        return text

DATASET_DICT={
    'yelp': {
        'from': ['positive', 'negative'], 
        'from_to': {
            'positive': 'negative',
            'negative': 'positive',
            },
        'full_style_description': None,
        'size': 500,
        'examples': [
            ('negative', 'this place is awful!', 'positive', 'this place is amazing!'),
            ('positive', 'definitely will buy another pair of socks from this store--they have the best socks ever', 'negative', 'definitely will NOT buy another pair of socks from this store--they have the worst socks ever'),
            ('negative', 'my wife and i were disappointed by the quality of the service--also, the food was pretty tasteless', 'positive', 'my wife and i were impressive by the quality of the service--also, the food was pretty delicious'),
            ('positive', 'i loved their black tea and hot chocolate selections!', 'negative', 'i hated their black tea and hot chocolate selections!'),
        ]
    },
    'yelp_train': {
        'from': ['positive', 'negative'], 
        'from_to': {
            'positive': 'negative',
            'negative': 'positive',
            },
        'full_style_description': None,
        'size': 500,
        'examples': [
            ('negative', 'this place is awful!', 'positive', 'this place is amazing!'),
            ('positive', 'definitely will buy another pair of socks from this store--they have the best socks ever', 'negative', 'definitely will NOT buy another pair of socks from this store--they have the worst socks ever'),
            ('negative', 'my wife and i were disappointed by the quality of the service--also, the food was pretty tasteless', 'positive', 'my wife and i were impressive by the quality of the service--also, the food was pretty delicious'),
            ('positive', 'i loved their black tea and hot chocolate selections!', 'negative', 'i hated their black tea and hot chocolate selections!'),
        ]
    },
    'yelp_dev': {
        'from': ['positive', 'negative'], 
        'from_to': {
            'positive': 'negative',
            'negative': 'positive',
            },
        'full_style_description': None,
        'size': 500,
        'examples': [
            ('negative', 'this place is awful!', 'positive', 'this place is amazing!'),
            ('positive', 'definitely will buy another pair of socks from this store--they have the best socks ever', 'negative', 'definitely will NOT buy another pair of socks from this store--they have the worst socks ever'),
            ('negative', 'my wife and i were disappointed by the quality of the service--also, the food was pretty tasteless', 'positive', 'my wife and i were impressive by the quality of the service--also, the food was pretty delicious'),
            ('positive', 'i loved their black tea and hot chocolate selections!', 'negative', 'i hated their black tea and hot chocolate selections!'),
        ]
    },
    'amazon': {
        'from': ['positive', 'negative'], 
        'from_to': {
            'positive': 'negative',
            'negative': 'positive',
            },
        'full_style_description': None,
        'size': 500,
        'examples' : [
            ('positive', 'very small but it works great in the car.', 'negative', 'very small and it works terribly in the car.'),
            ('positive', 'i really loved it and will use it alot.', 'negative', 'i really disliked it and will not use it again.'),
            ('positive', 'it gets the job done and for the price you can t beat it.', 'negative', 'it does not work well and it was expensive.'),
            ('negative', 'i will never buy anything from this brand again.', 'positive', 'i will buy from this brand again.'),
            ('negative', 'i have to say that i am not a fan of this item.', 'positive', 'i have to say that i am a big fan of this item'),
            ('negative', 'i bought the charger in june and it was broken by august.', 'positive', 'i bought the charger in june and it still works well.'),
        ],
    },
    'amazon_train': {
        'from': ['positive', 'negative'], 
        'from_to': {
            'positive': 'negative',
            'negative': 'positive',
            },
        'full_style_description': None,
        'size': 500,
        'examples' : [
            ('positive', 'very small but it works great in the car.', 'negative', 'very small and it works terribly in the car.'),
            ('positive', 'i really loved it and will use it alot.', 'negative', 'i really disliked it and will not use it again.'),
            ('positive', 'it gets the job done and for the price you can t beat it.', 'negative', 'it does not work well and it was expensive.'),
            ('negative', 'i will never buy anything from this brand again.', 'positive', 'i will buy from this brand again.'),
            ('negative', 'i have to say that i am not a fan of this item.', 'positive', 'i have to say that i am a big fan of this item'),
            ('negative', 'i bought the charger in june and it was broken by august.', 'positive', 'i bought the charger in june and it still works well.'),
        ],
    },
    'amazon_dev': {
        'from': ['positive', 'negative'], 
        'from_to': {
            'positive': 'negative',
            'negative': 'positive',
            },
        'full_style_description': None,
        'size': 500,
        'examples' : [
            ('positive', 'very small but it works great in the car.', 'negative', 'very small and it works terribly in the car.'),
            ('positive', 'i really loved it and will use it alot.', 'negative', 'i really disliked it and will not use it again.'),
            ('positive', 'it gets the job done and for the price you can t beat it.', 'negative', 'it does not work well and it was expensive.'),
            ('negative', 'i will never buy anything from this brand again.', 'positive', 'i will buy from this brand again.'),
            ('negative', 'i have to say that i am not a fan of this item.', 'positive', 'i have to say that i am a big fan of this item'),
            ('negative', 'i bought the charger in june and it was broken by august.', 'positive', 'i bought the charger in june and it still works well.'),
        ],
    },
    'gyafc': {
        'from': ['informal', 'formal'], 
        'from_to': {
            'informal': 'formal',
            'formal': 'informal',
            },
        'full_style_description': None,
        'size': 500,
        'examples' : [
            ('informal', 'sorry but donnt know if i can do this alone.', 'formal', 'I am sorry, but I don\'t know if I can do this alone.'),
            ('formal', 'I am going to ask him to come to the concert with me, and I hope he accepts my invitation.', 'informal', 'gonna ask him to come to the concert with me and hope he says yes :)'),
            ('informal', 'that sucks man but u gotta move on', 'formal', 'That is unfortunate, but you need to move on'),
            ('formal', 'And I am sorry that you and your girlfriend broke up last week.', 'informal', 'and im sorry that u and ur girlfriend broke up last week...'),
        ]
    },
    'gyafc_train': {
        'from': ['informal', 'formal'], 
        'from_to': {
            'informal': 'formal',
            'formal': 'informal',
            },
        'full_style_description': None,
        'size': 500,
        'examples' : [
            ('informal', 'sorry but donnt know if i can do this alone.', 'formal', 'I am sorry, but I don\'t know if I can do this alone.'),
            ('formal', 'I am going to ask him to come to the concert with me, and I hope he accepts my invitation.', 'informal', 'gonna ask him to come to the concert with me and hope he says yes :)'),
            ('informal', 'that sucks man but u gotta move on', 'formal', 'That is unfortunate, but you need to move on'),
            ('formal', 'And I am sorry that you and your girlfriend broke up last week.', 'informal', 'and im sorry that u and ur girlfriend broke up last week...'),
        ]
    },
    'gyafc_dev': {
        'from': ['informal', 'formal'], 
        'from_to': {
            'informal': 'formal',
            'formal': 'informal',
            },
        'full_style_description': None,
        'size': 500,
        'examples' : [
            ('informal', 'sorry but donnt know if i can do this alone.', 'formal', 'I am sorry, but I don\'t know if I can do this alone.'),
            ('formal', 'I am going to ask him to come to the concert with me, and I hope he accepts my invitation.', 'informal', 'gonna ask him to come to the concert with me and hope he says yes :)'),
            ('informal', 'that sucks man but u gotta move on', 'formal', 'That is unfortunate, but you need to move on'),
            ('formal', 'And I am sorry that you and your girlfriend broke up last week.', 'informal', 'and im sorry that u and ur girlfriend broke up last week...'),
        ]
    },
    'jfleg': {
        'from': ['ungrammatical'], 
        'from_to': {
            'ungrammatical': 'grammatical',
            },
        'full_style_description': None,
        'size': 747,
        'examples': [
            ('ungrammatical', 'There are several reason.', 'grammatical', 'There are several reasons.'),
            ('ungrammatical', 'To my surprize nothing happened.', 'grammatical', 'To my surprise, nothing happened.'),
            ('ungrammatical', 'This is important thing.', 'grammatical', 'This is an important thing.'),
            ('ungrammatical', 'Water is needed for alive.', 'grammatical', 'Water is necessary to live.'),
            ('ungrammatical', 'And young people spend time more ther lifestile.', 'grammatical', 'And young people spend more time on their lifestyles.'),
            ('ungrammatical', 'Both of these men have dealed with situations in an unconventional manner and the results are with everyone to see.', 'grammatical', 'Both of these men have dealt with situations in an unconventional manner and the results are plain to see.'),
        ],
    },
     'shakespeare': {
        'from': ['Shakespearean',], 
        'from_to': {
            'Shakespearean': 'modern',
            },
        'full_style_description': None,
        'size': 599,
        'examples': [
            ('Shakespearean', 'What hast thou there?', 'modern', 'What have you got there?'),
            ('Shakespearean', 'What say\'st thou, my dear nurse?', 'modern', 'what did you say, my dear nurse?'),
            ('Shakespearean', 'And how doth she?', 'modern', 'And how is she doing?'),
            ('Shakespearean', 'Talk not to me, for I\'ll not speak a word.', 'modern', 'Don\'t talk to me, because I won\'t answer you.'),
            ('Shakespearean', 'Pardon, I beseech you!', 'modern', 'Forgive me, I beg you!'),
            ('Shakespearean', 'All men call thee fickle.', 'modern', 'All men say you are changeable.'),
            ('Shakespearean', 'And sayest thou yet that exile is not death?', 'modern','And you still say that exile is not death!'),
        ],
    },
    'shakespeare_train': {
        'from': ['Shakespearean', 'modern'], 
        'from_to': {
            'Shakespearean': 'modern',
            'modern': 'Shakespearean'
            },
        'full_style_description': {
            'Shakespearean': 'written in old English',
            'modern': 'written in modern English',
            },
        'size': 599,
        'examples': [
            ('Shakespearean', 'What hast thou there?', 'modern', 'What have you got there?'),
            ('Shakespearean', 'What say\'st thou, my dear nurse?', 'modern', 'what did you say, my dear nurse?'),
            ('Shakespearean', 'And how doth she?', 'modern', 'And how is she doing?'),
            ('Shakespearean', 'Talk not to me, for I\'ll not speak a word.', 'modern', 'Don\'t talk to me, because I won\'t answer you.'),
            ('Shakespearean', 'Pardon, I beseech you!', 'modern', 'Forgive me, I beg you!'),
            ('Shakespearean', 'All men call thee fickle.', 'modern', 'All men say you are changeable.'),
            ('Shakespearean', 'And sayest thou yet that exile is not death?', 'modern','And you still say that exile is not death!'),
        ],
    },
    'shakespeare_dev': {
        'from': ['Shakespearean', 'modern'], 
        'from_to': {
            'Shakespearean': 'modern',
            'modern': 'Shakespearean'
            },
        'full_style_description': {
            'Shakespearean': 'written in old English',
            'modern': 'written in modern English',
            },
        'size': 599,
        'examples': [
            ('Shakespearean', 'What hast thou there?', 'modern', 'What have you got there?'),
            ('Shakespearean', 'What say\'st thou, my dear nurse?', 'modern', 'what did you say, my dear nurse?'),
            ('Shakespearean', 'And how doth she?', 'modern', 'And how is she doing?'),
            ('Shakespearean', 'Talk not to me, for I\'ll not speak a word.', 'modern', 'Don\'t talk to me, because I won\'t answer you.'),
            ('Shakespearean', 'Pardon, I beseech you!', 'modern', 'Forgive me, I beg you!'),
            ('Shakespearean', 'All men call thee fickle.', 'modern', 'All men say you are changeable.'),
            ('Shakespearean', 'And sayest thou yet that exile is not death?', 'modern','And you still say that exile is not death!'),
        ],
    },
    'symbolic_manipulation': {
        'from': ['symbolic',], 
        'from_to': {
            'symbolic': 'English',
            },
        'full_style_description': None,
        'size': 1000,
        'examples': [
            ('symbolic', 'apple > seven', 'English', 'apple is greater than seven'),
            ('symbolic', 'tiger < robin', 'English', 'tiger is less than robin'),
            ('symbolic', 'cyan > green', 'English', 'cyan is greater than green'),
            ('symbolic', 'apple < dog', 'English', 'apple is less than dog'),
            ('symbolic', 'yellow > apple', 'English', 'yellow is greater than apple'),
            ('symbolic', 'brown < five', 'English', 'brown is less than five'),
        ],
    },
}


# Perform inference
from tqdm import tqdm
with torch.no_grad():
    def run_inference(
            model, tokenizer, data, k_samples, orig_style, opp_style, save_path, \
            num_examplars, max_model_token_length, batch_size, device, all_prompts_combinations, examplar_list, lower_output=True,
    ):
        '''Run LLM zero-shot / few-shot inference
        
        Args:
            model (`transformers.Pretrained_model`):LLM, used for inference.
            tokenizer (`transformers.Tokenizer`): tokenizer of LLM.
            data (`list of str`): input sentence list.
            k_samples (`int`): sampling times when generation.
            orig_style (`str`): original style.
            opp_style (`str`): opposite style.
            save_path (`str`): save path of inference results.
            num_examplars (`int`): number of examplars in prompt.
                
                '0' means zero-shot.
                '4' means few-shot.

            max_model_token_length (`int`): max model decoded token length.
            batch_size (`int`): batch size of inference data.
            device (`torch.device`): 'cuda' or 'cpu'.
            all_prompts_combinations (`dict`): all prompts combinations cross datasets.
                'opp_style' is the key.
            examplar_list (`list of str`, None): list of examplars in prompt.
                
                None, when 'num_examplars' is 0. 
        '''
        prompts = [] # (prompt_num*len(data), seq_len)
        texts = []
        labels = []
        delimiters = []
        all_prompts = all_prompts_combinations[opp_style]
        num = len(all_prompts)
        for text in data:
            text = text.replace('\n', '')
            for prompt_dict in all_prompts:
                if 'train_v4' in save_path:
                    prompt = generate_prompt_train_v4(
                        text=text,
                        template=prompt_dict['prompt_word'],
                        source_style=prompt_dict['src_style_word'],
                        target_style=prompt_dict['tgt_style_word']
                    )
                elif '_2_' in save_path:
                    prompt = generate_prompt_train_v5(
                        text=text,
                        template=prompt_dict['prompt_word'],
                        examplar_list=examplar_list,
                    )
                else:
                    prompt = generate_prompt(
                        text=text,
                        template=prompt_dict['prompt_word'],
                        source_style=prompt_dict['src_style_word'],
                        target_style=prompt_dict['tgt_style_word'],
                        delim_left=prompt_dict['delimiter_word'][0],
                        delim_right=prompt_dict['delimiter_word'][1],
                        examplar_list=examplar_list,
                    )
                prompts.append(prompt)
                texts.append(text)
                labels.append(prompt_dict['label'])
                if 'train_v3' in save_path:
                    if prompt[-1] == '{':
                        delimiters.append(['{','}'])
                    elif prompt[-1] == '"':
                        delimiters.append(['"','"'])
                    else:
                        raise ValueError(f'Delimiter value  error in "{prompt}"')
                else:
                    delimiters.append(prompt_dict['delimiter_word'])

        generated_outputs = []
        prompts_batch = make_batch(prompts, batch_size)
        delimiters_batch = make_batch(delimiters, batch_size)
        texts_batch = make_batch(texts, batch_size)
        pbar = tqdm(zip(prompts_batch, delimiters_batch, texts_batch), total=len(prompts_batch),desc='Generating examples')
        for i, (batch, delimiter_batch, text_batch) in enumerate(pbar):
            if i == len(prompts_batch):
                break
            
            b = tokenizer(batch, padding=True, return_tensors="pt")
            input_ids, attention_mask = b.input_ids.to(device), b.attention_mask.to(device)
            
            text_tokenized = tokenizer(text_batch, padding=True, return_tensors="pt")
            text_input_ids = text_tokenized.input_ids
            # hack: speed up generation hack
            input_len = input_ids.shape[1]
            src_len = text_input_ids.shape[1]
            
            model.generation_config.max_new_tokens = max(src_len*1.5, src_len+10)
            
            try:
                generated_ids = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    do_sample=True,
                    temperature=0.9,
                    top_k=10,
                    num_return_sequences=k_samples,
                    generation_config=model.generation_config,
                ) #
            
                generated_ids = generated_ids.reshape(len(batch), k_samples, -1) # (bs, k_samples, seq_len)
                new_generated_ids = generated_ids[:, :, input_len:]

                for k in range(len(batch)):
                    samples = []
                    delim_left, delim_right = delimiter_batch[k][0], delimiter_batch[k][1]
                    for kk in range(k_samples):
                        output = tokenizer.decode(new_generated_ids[k, kk])
                        generated_output = clean_output(output, delim_left=delim_left, delim_right=delim_right, start_idx=(num_examplars+1)*2, lower_output=lower_output) # 
                        samples.append(generated_output)
                    generated_outputs.append(samples)
            
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(text_batch)
                    for k in range(len(batch)):
                        samples = []
                        for kk in range(k_samples):
                            samples.append("")
                        generated_outputs.append(samples)
                    continue
            

        batch_prompts = make_batch(prompts, num)
        batch_labels = make_batch(labels, num)
        batch_generated_outputs = make_batch(generated_outputs, num)
        # make generated output
        # Print the generated output
        with open(save_path, 'w') as f:
            for k in range(len(data)): # batch_generated_outputs: (bs, k_samples, seq_len)
                output_dict = {

                }
                output_dict['text'] = data[k].replace('\n', '')
                output_dict['prompts'] = batch_prompts[k]
                output_dict['labels'] = batch_labels[k]
                output_dict['generated_output'] = batch_generated_outputs[k]
                print(json.dumps(output_dict), file=f)

def get_all_prompts_combinations(mapping_path):
    '''Get all prompts combinations across dataset.
    
    Args:
        mapping_path (`str`): path of 'prompts_labels_mapping'
    Returns:
        all_prompts_combinations (`dict`): dict of all prompts.
            keys are all target styles.
    '''
    all_prompts_combinations = None
    mapping_path = mapping_path
    with open(mapping_path, 'r', encoding='utf-8') as f:
        all_prompts_combinations = json.load(f)
    return all_prompts_combinations

from tqdm import tqdm
from utils.prompt import clean_output

import numpy as np

with torch.no_grad():
    def get_matched_prompt(model, tokenizer, all_score_data_path, label_prompt_dict, device, topk, random_topk=-1, examplar_list=[]):
        '''Get matched prompts, including: prompts, labels and texts.

        Args:
            model (`transformers.Pretrained_model`): prompt match model.
            tokenizer (`transformers.Tokenizer`): tokenizer of prompt match model.
            all_score_data_path (`str`): path of text-prompts all score data.
            label_prompt_dict (`dict`): dict of label-prompt mapping.
            topk (`int`): match `topk` prompts.
            random_topk (`int`): whether or not random match `random_topk` prompts.

                - `random_topk` < 0, not random match,
                - `random_topk` > 0, random match 'random_topk' prompts.
        
        Returns:
            prompt_data (`list of str`): matched `topk`(or `random_topk`) prompt (template filled with text).
                size of `prompt_data` = lines of text x `topk(or `random_topk`)`
            label_data (`list of str`): corresponding label of prompt.
            ref_text_data (`list of str`): reference input text.
        '''
        prompt_data = []
        label_data = []
        delimiter_data = []
        ref_text_data = []
        with open(all_score_data_path, 'r', encoding='utf-8') as f:
            for line in f.readlines(): 
                # print('*** Debuging `def get_matched_prompt`')
            # for line in f.readlines():
                line = json.loads(line)
                text = line['text']
                labels = line['labels']
                # scores = line['scores']
                # gt_sorted_labels = sorted(labels, key= lambda x: scores[x-min(labels)], reverse=True)
                # print(sorted_labels)
                # origin_pos = gt_sorted_labels.index(prompt_label)
                # print(pos)

                batch = []
                # import pdb
                # pdb.set_trace()
                for label in labels:
                    prompt_dict = label_prompt_dict[label]
                    examplar_dict = get_examplar_dict(examplar_list)
                    batch.append(format_prompt(text, prompt_dict, examplar_dict))
                input_tokenized = tokenizer(batch, padding='longest', truncation=True, max_length=512, return_tensors='pt').to(device=device)
                if 'token_type_ids' in input_tokenized.keys():
                    input_ids, attention_mask, token_type_ids = input_tokenized.input_ids, input_tokenized.attention_mask, input_tokenized.token_type_ids
                else:
                    token_type_ids = None
                    input_ids, attention_mask = input_tokenized.input_ids, input_tokenized.attention_mask
                similarity_batch = model.score_function(
                    input_ids,
                    attention_mask,
                    token_type_ids
                )
                # pdb.set_trace()
                # 取 最大值score 对应的prompt
                sorted_matched_labels = sorted(range(len(similarity_batch)), key=lambda k: similarity_batch[k], reverse=True)
                sorted_matched_labels = np.array(sorted_matched_labels) + min(labels)
                if random_topk > 0:
                    # print(f"*** Random sample {args.random_top_k}")
                    topk_matched_labels = []
                    for i in range(random_topk):
                        # topk_matched_labels.append(np.random.randint(0, len(labels)))
                        topk_matched_labels.append(np.random.randint(min(labels), max(labels)+1))
                    # from warnings import warn
                    # warn('You choose a Fix Matched Prompt. Check if it is EXPECTED!')
                    # topk_matched_labels.append(18)
                else:
                    topk_matched_labels = sorted_matched_labels[:topk]
                for l in topk_matched_labels:
                    prompt_data_idx = l-min(labels)
                    prompt_data.append(batch[prompt_data_idx])
                    label_data.append(l)
                    ref_text_data.append(text)
                    if 'train_v3' in all_score_data_path:
                        d = batch[prompt_data_idx][-1]
                        if d == '"':
                            delimiter_data.append(['"', '"'])
                        elif d == '{':
                            delimiter_data.append(['{', '}'])
                        else:
                            raise ValueError('Delimiter value error')
                    
                # matched_pos = len(labels) + 1
                # for t in topk_matched_labels:
                #     cur_pos = gt_sorted_labels.index(t)
                #     if cur_pos < matched_pos:
                #         matched_pos = cur_pos
                # print('original prompt position: ', origin_pos)
                # print(' matched prompt position: ', matched_pos)
                # print()
                # if matched_pos <= origin_pos:
                #     num_true_matched += 1
        return prompt_data, label_data, ref_text_data, delimiter_data

with torch.no_grad():
    def get_matched_prompt_by_thresholds(model, tokenizer, all_score_data_path, label_prompt_dict, thresholds, examplar_list=[], device='cpu'):
        '''Get matched prompts, including: prompts, labels and texts.

        Args:
            model (`transformers.Pretrained_model`): prompt match model.
            tokenizer (`transformers.Tokenizer`): tokenizer of prompt match model.
            all_score_data_path (`str`): path of text-prompts all score data.
            label_prompt_dict (`dict`): dict of label-prompt mapping.
            thresholds (`list of float`): thresholds of each prompt class
        Returns:
            prompt_data (`list of str`): matched `topk`(or `random_topk`) prompt (template filled with text).
                size of `prompt_data` = lines of text x `topk(or `random_topk`)`
            label_data (`list of str`): corresponding label of prompt.
            ref_text_data (`list of str`): reference input text.
        '''
        prompt_data = []
        label_data = []
        delimiter_data = []
        ref_text_data = []
        batch_size = []
        count = 0
        with open(all_score_data_path, 'r', encoding='utf-8') as f:
            for line in f.readlines(): 
                line = json.loads(line)
                text = line['text']
                labels = line['labels']

                batch = []
                # import pdb
                # pdb.set_trace()
                for label in labels:
                    match_prompt = label_prompt_dict[label]['prompt_word']
                    batch.append(generate_prompt_train_v5(text, match_prompt, examplar_list=examplar_list))
                input_tokenized = tokenizer(batch, padding='longest', return_tensors='pt').to(device=device)
                if 'token_type_ids' in input_tokenized.keys():
                    input_ids, attention_mask, token_type_ids = input_tokenized.input_ids, input_tokenized.attention_mask, input_tokenized.token_type_ids
                else:
                    token_type_ids = None
                    input_ids, attention_mask = input_tokenized.input_ids, input_tokenized.attention_mask
                similarity_batch = model.score_function(
                    input_ids,
                    attention_mask,
                    token_type_ids
                )
                # pdb.set_trace()
                # 取 最大值score 对应的prompt
                similarity_batch_np = torch.nn.functional.sigmoid(similarity_batch).detach().clone().cpu().view(-1).numpy() # (bs, )
                thresholds_np = np.array(thresholds)
                matched_labels = np.argwhere(similarity_batch_np > thresholds_np).reshape(-1)

                if(len(matched_labels)) == 0:
                    matched_labels = labels
                count += len(matched_labels) 
                for l in matched_labels:
                    prompt_data_idx = l-min(labels)
                    prompt_data.append(batch[prompt_data_idx])
                    label_data.append(l)
                    ref_text_data.append(text)
                    if 'train_v3' in all_score_data_path:
                        d = batch[prompt_data_idx][-1]
                        if d == '"':
                            delimiter_data.append(['"', '"'])
                        elif d == '{':
                            delimiter_data.append(['{', '}'])
                        else:
                            raise ValueError('Delimiter value error')
                        
                batch_size.append(len(matched_labels))
        print(count)
        return prompt_data, label_data, ref_text_data, delimiter_data, batch_size


def prompt_metric(all_score_data_path, prompt_label, matched_label_by_score):
    ''' Performance metric of matched prompt.

    Args:
        all_score_data_path (`str`): path of text-prompts all score data.
        prompt_label (`int`): label of fixed label.
        matched_label_by_score (`list of int`): matched label select by rank score.
    '''
    with open(all_score_data_path, 'r', encoding='utf-8') as f:
        num_true_matched = 0
        count = 0
        for line, matched_label in zip(f.readlines(), matched_label_by_score):
            line = json.loads(line)
            text = line['text']
            labels = line['labels']
            scores = line['scores']
            gt_sorted_labels = sorted(labels, key= lambda x: scores[x-min(labels)], reverse=True)
            # print(sorted_labels)
            origin_pos = gt_sorted_labels.index(prompt_label)
            # print(pos)
            matched_pos = gt_sorted_labels.index(matched_label)
            if matched_pos <= origin_pos:
                num_true_matched += 1
            count += 1
        print('Original prompt label: ', prompt_label)
        print('Matched Prompt Accuracy: ', 1.*num_true_matched / count)