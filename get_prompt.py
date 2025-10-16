import os
import json
import argparse
from archive.template_train.train_v3_n_2_p_20_latest.pool.prompts import get_templates
class Prompt:
    def __init__(self, src_styles, tgt_styles, style_pool, prompt_pool, delimiter_pool=None):
        self.src_styles = src_styles
        self.tgt_styles = tgt_styles
        self.style_pool = style_pool
        self.prompt_pool = prompt_pool
        self.delimiter_pool = delimiter_pool
        self.final_prompt_combinations = None
    
    def get_prompts_labels_mapping(self, mapping_save_path):
        assert self.final_prompt_combinations is not None, 'Get prompt combinations before label mapping.'
        
        # initial empty file
        with open(mapping_save_path, 'w', encoding='utf-8') as f:
            f.writelines(json.dumps(self.final_prompt_combinations))

    def get_prompt_combinations(self):
        '''
        args:
            self.tgt_styles: list of str, eg. ['negative', 'positive']
            self.src_styles: None or list of str, as 'tgt_styles'
            self.style_pool: dict of style
            self.prompt_pool: list of prompt
        
        return: 
            self.final_prompt_combinations: dict , eg. {'negative': {'label':0, 'src_style_word':xxx, 'tgt_style_word':xxx, 'prompt_word':xxx}}
            1. source_style is None ---> prompt, which dosen't have source_style
            2. source_style is not None ---> prompt, no matter
        '''
        tgt_styles = self.tgt_styles
        src_styles = self.src_styles
        prompt_pool = self.prompt_pool
        style_pool = self.style_pool
        delimiter_pool = self.delimiter_pool

        i = 0
        prompts = {}
        for tgt_style, src_style in zip(tgt_styles, src_styles):
            prompts[tgt_style] = []
            tgt_style_words = style_pool[tgt_style]
            src_style_words = style_pool[src_style]
            for prompt_word in prompt_pool:
                if 'source_style' not in prompt_word:
                    for tgt_style_word in tgt_style_words:
                        if delimiter_pool is not None:
                            for key in delimiter_pool.keys():
                                prompts[tgt_style].append({'label':i, 'src_style_word':None, 'tgt_style_word':tgt_style_word, 'prompt_word':prompt_word, 'delimiter_word':delimiter_pool[key]})
                                i += 1
                        else:
                            prompts[tgt_style].append({'label':i, 'src_style_word':None, 'tgt_style_word':tgt_style_word, 'prompt_word':prompt_word})
                            i += 1
                else:
                    for tgt_style_word in tgt_style_words:
                        for src_style_word in src_style_words:
                            if delimiter_pool is not None:
                                for key in delimiter_pool.keys():
                                    prompts[tgt_style].append({'label':i, 'src_style_word':src_style_word, 'tgt_style_word':tgt_style_word, 'prompt_word':prompt_word, 'delimiter_word':delimiter_pool[key]})
                                    i += 1
                            else:
                                prompts[tgt_style].append({'label':i, 'src_style_word':src_style_word, 'tgt_style_word':tgt_style_word, 'prompt_word':prompt_word})
                                i += 1
        self.final_prompt_combinations = prompts

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, default='archive/template_test/fixed')
    args = parser.parse_args()

    # 设置路径
    dir = args.dir
    style_pool_path = os.path.join(dir, 'pool/style')
    prompt_pool_path = os.path.join(dir, 'pool/prompt')
    delimiter_pool_path = os.path.join(dir, 'pool/delimiter')
    styles_path = os.path.join(dir, 'styles')
    mapping_save_path = os.path.join(dir, 'prompts_labels_mapping')

    # 设置Styles
    with open(styles_path, 'r', encoding='utf-8') as f:
        styles_dict = json.load(f)
    src_styles = styles_dict['src_styles']
    tgt_styles = styles_dict['tgt_styles']
    print('*** source styles:')
    print(src_styles)
    print('*** target styles:')
    print(tgt_styles)

    assert len(tgt_styles) == len(src_styles), 'Number of source styles should be equal to target styles'


    # style池 和 prompt池
    style_pool = None
    with open(style_pool_path, 'r', encoding='utf-8') as f:
        style_pool = json.load(f)
    prompt_pool = []
    if "_2_" in args.dir:
        prompts_dict = get_templates()
        for v in prompts_dict.values():
            prompt_pool.append(v)
    else:
        with open(prompt_pool_path, 'r', encoding='utf-8') as f:
            prompt_pool = []
            for line in f.readlines():
                prompt_pool.append(line.replace('\n', ''))
    delimiter_pool = None
    if os.path.exists(delimiter_pool_path):
        with open(delimiter_pool_path, 'r', encoding='utf-8') as f:
            delimiter_pool = json.load(f)

    # 构造Prompt
    p = Prompt(src_styles, tgt_styles, style_pool, prompt_pool, delimiter_pool)
    p.get_prompt_combinations()
    p.get_prompts_labels_mapping(mapping_save_path = mapping_save_path)


    