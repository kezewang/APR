def get_templates():
    '''
    Return a dictionary of templates.
    '''
    templates = {
        'PROMPT_1': '''Here is a text, which is negative: {{{source_sentence}}} Here is a rewrite of the text, which is positive: {{''',
        'PROMPT_2': '''Q: How can you rephrase the following sentence to convey a positive emotion?
"{source_sentence}"
A: Sure, here's a positively phrased version "''',
        'PROMPT_3': '''Compared to the pessimistic tone of {{{source_sentence}}}, let's reframe it with a positive outlook: {{''',
        'PROMPT_4': '''Transform the following sentence with a positive twist:
Original: "{source_sentence}"
Positive Transformation: "''',
        'PROMPT_5': '''Negative Style: {{{source_sentence}}}
Positive Style: {{''',
        'PROMPT_6': '''Person A: The given sentence seems a bit negative: "{source_sentence}"

Person B: No worries! Let's rephrase it in a positive light: "''',
        'PROMPT_7': '''Transform the following sentence into a more optimistic version: "{source_sentence}". Your positive rewrite could be: "''',
        'PROMPT_8': '''Rewrite the sentence to make it sound more positive than before. The original sentence is: {{{source_sentence}}}. Now, make it shine with positivity: {{''',
        'PROMPT_9': '''Revise the sentence using positive language, while preserving its original meaning: "{source_sentence}". The revised version could be: "''',
        'PROMPT_10': '''Q: How can you rephrase the following sentence to convey a positive emotion? "{source_sentence}"
A: Here's a positive spin on that sentence: "''',
        'PROMPT_11': '''To heighten the positive sentiment in "{source_sentence}", you could rephrase it as: "''',
        'PROMPT_12': '''Modify certain words in {{{source_sentence}}} to make it express positive emotion while maintaining coherence: {{''',
        'PROMPT_13': '''Imagine the same idea with a joyful tone. Rewrite the sentence "{source_sentence}" to include positive words and phrases that emphasize happiness and optimism: "''',
        'PROMPT_14': '''Revise the sentence {{{source_sentence}}} to include uplifting words and phrases while keeping its meaning intact: {{''',
        'PROMPT_15': '''Incorporate positive language into the sentence "{source_sentence}" to emphasize the optimistic side of the situation "''',
        'PROMPT_16': '''Just modify certain words in {{{source_sentence}}} to infuse it with positivity while keeping it coherent {{''',
        'PROMPT_17': '''How could we infuse a touch of positivity into the sentence "{source_sentence}"? Please rephrase it to convey a more optimistic sentiment: "''',
        'PROMPT_18': '''Original: {{{source_sentence}}}
Positive Rewrite: {{''',
        'PROMPT_19': '''Revise {{{source_sentence}}} to evoke a positive emotion, using synonyms and expressions that carry a joyful and enthusiastic tone {{''',
        'PROMPT_20': '''Q: How can you rephrase {{{source_sentence}}} to infuse it with positivity and optimism while keeping the meaning intact?
A: "'''
    }
    
    return templates