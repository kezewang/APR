import sys
sys.path.insert(0, '..')
import os
import re

PATTERN_1 = r"(?P<value>\s[\.\?!;,…:]|'')" #\'!\";,:-——…<>{}()])"
PATTERN_2 = r"(?P<value>\sn't)"
PATTERN_3 = r"(?P<value>[\w]\s'[\w]+)" # ?
PATTERN_4 = r"(?P<value>``\s)"
PATTERN_5 = r"(?P<value>\s--\s)"
patterns = [
    PATTERN_1,
    PATTERN_2,
    PATTERN_3,
    PATTERN_4,
    PATTERN_5
]
def clean_space(matched):
    return(matched.group('value').replace(' ', ''))

def data_clean_yelp(line):
    # print('origin:')
    # print(line)
    # Clean extra white-space
    line = re.sub(r'\s+', ' ', line)
    line = re.sub(r'\s$', '', line)
    # print('clean extra:')
    # print(line)
    for pattern in patterns:
        line = re.sub(pattern, clean_space, line)
    return line

def data_clean_amazon(line):
    # print('origin:')
    # print(line)

    # 'i don t ' -> 'i don't '
    line = re.sub(r"n t ", r"n't ", line)

    # Clean extra white-space
    line = re.sub(r'\s+', ' ', line)
    # line = re.sub(r'\s$', '', line)
    # print('clean extra:')
    # print(line)

    for pattern in patterns:
        line = re.sub(pattern, clean_space, line)
    return line

def data_clean_shakespeare(line):
    # print('origin:')
    # print(line)

    # Clean extra white-space
    line = re.sub(r'\s+', ' ', line)
    # line = re.sub(r'\s$', '', line)
    # print('clean extra:')
    # print(line)

    patterns = [
        PATTERN_1,
        PATTERN_2,
        PATTERN_4,
        PATTERN_5
    ]
    for pattern in patterns:
        line = re.sub(pattern, clean_space, line)
    return line

def data_clean_gyafc(line):
    # print('origin:')
    # print(line)

    # Clean extra white-space
    line = re.sub(r'\s+', ' ', line)
    # line = re.sub(r'\s$', '', line)
    # print('clean extra:')
    # print(line)

    # Lower outputs
    line = line.lower()
    for pattern in [PATTERN_1, PATTERN_2, PATTERN_3, PATTERN_5]:
        line = re.sub(pattern, clean_space, line)

    return line

def data_clean(input_path, output_path, clean_function):
    # Initialize empty file
    with open(output_path, 'w', encoding='utf-8') as writer:
        pass
    with open(input_path, 'r', encoding='utf-8') as f:
        with open(output_path, 'a', encoding='utf-8') as writer:
            for line in f.readlines():
                line = line.replace('\n', '')
                line_cleaned = clean_function(line)
                writer.writelines(line_cleaned + '\n')

def compare_dataset(path1, path2):
    lines_1 = []
    lines_2 = []
    with open(path1, 'r', encoding='utf-8') as f:
        lines_1 = f.readlines()
    with open(path2, 'r', encoding='utf-8') as f:
        lines_2 = f.readlines()
    for line1, line2 in zip(lines_1, lines_2):
        if line1 != line2:
            print(line1 + line2)

if __name__ == "__main__":
    # Debug
    # ***************************************************
    # line =  'this one does the job i need it for !  . '
    # pattern = '(?P<value>\s[!+-=——,$%^，。？、~@#￥%……&*《》<>「」{}【】()])'
    # data_clean(line, pattern, line)
    # ***************************************************
    
    # Debug clean function
    # ************************************
    # Amazon
    # INPUT_PATH = 'archive/dataset/amazon/gt_positive_output.txt'
    # OUTPUT_PATH = 'archive/dataset/amazon/clean/gt_positive_output.txt'
    # data_clean(INPUT_PATH, OUTPUT_PATH, data_clean_amazon)
    # PATH1 = 'archive/dataset/amazon/clean/gt_positive_output.txt'
    # PATH2 = 'archive/dataset/amazon_clean/gt_positive_output.txt'
    # compare_dataset(PATH1, PATH2)

    # Yelp
    # INPUT_PATH = 'archive/dataset/yelp/gt_positive_output.txt'
    # OUTPUT_PATH = 'archive/dataset/yelp/clean/gt_positive_output.txt'
    # data_clean(INPUT_PATH, OUTPUT_PATH, data_clean_yelp)
    # PATH1 = 'archive/dataset/yelp/clean/gt_positive_output.txt'
    # PATH2 = 'archive/dataset/yelp_clean/gt_positive_output.txt'
    # compare_dataset(PATH1, PATH2)
    # ************************************

    # 清洗 Amazon 训练集的额外空格
    # INPUT_PATH = 'archive/dataset/amazon_dev/positive_input.txt'
    # OUTPUT_PATH = 'archive/dataset/amazon_dev_clean/positive_input.txt'
    # data_clean(INPUT_PATH, OUTPUT_PATH, data_clean_amazon)

    # 清洗 Yelp 训练集的额外空格
    # INPUT_PATH = 'archive/dataset/yelp_dev/negative_input.txt'
    # OUTPUT_PATH = 'archive/dataset/yelp_dev_clean/negative_input.txt'
    # data_clean(INPUT_PATH, OUTPUT_PATH, data_clean_yelp)
    # sents = None
    # with open(OUTPUT_PATH, 'r', encoding='utf-8') as f:
    #     sents = filter(lambda x: len(x)>10, f.readlines()) # 筛选出长度不超过10的句子
    # with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    #     for sent in sents:
    #         f.writelines(sent)
    

    # # # # 清洗 Shakespeare
    # INPUT_PATH = 'archive/dataset/Shakespearizing-Modern-English-master/data/train.original.nltktok'
    # OUTPUT_PATH = 'archive/dataset/shakespearev2_train_clean/Shakespearean_input.txt'
    # data_clean(INPUT_PATH, OUTPUT_PATH, data_clean_shakespeare)

    # "On Learning Text Style Transfer with Direct Rewards" 2021
    # data_clean(INPUT_PATH, OUTPUT_PATH, data_clean_yelp)
    # PATH1 = 'archive/dataset/yelp/clean/gt_positive_output.txt'
    # PATH2 = 'archive/dataset/yelp_clean/gt_positive_output.txt'
    # compare_dataset(PATH1, PATH2)
    # ************************************

    # 处理GYAFC （为了和前人对比，这里将其处理为小写）
    INPUT_PATH = 'archive/dataset/gyafc_clean/gt_formal_input.txt'
    OUTPUT_PATH = 'archive/dataset/gyafc_clean/gt_formal_input_lower.txt'
    data_clean(INPUT_PATH, OUTPUT_PATH, data_clean_gyafc)

