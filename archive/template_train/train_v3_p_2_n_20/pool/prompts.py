def get_templates():
    '''
    Return a dictionary of templates.
    '''
    templates = {
        'PROMPT_1': '''Here is a text, which is positive: {{{source_sentence}}} Here is a rewrite of the text, which is negative: {{''',
        'PROMPT_2': '''Step 1: Begin with the sentence, "{source_sentence}" which is positive or neutral in tone.
Step2: Inject negativity into the sentence by rephrasing it, resulting in "''',
        'PROMPT_3': '''Could you transform this sentence into one that carries a negative emotional context? 
Original Sentence: "{source_sentence}"
Negative Version: "''',
        'PROMPT_4': '''Here is a sentence with a positive tone: {{{source_sentence}}} Here's a revised version reflecting the negativity: {{''',
        'PROMPT_5': '''Q: How would you rephrase the following positive sentence to convey a negative tone? "{source_sentence}"
A: Sentence with negative emotion: "''',
        'PROMPT_6': '''Can you transform this sentence into one that drips with negativity? "{source_sentence}" "''',
        'PROMPT_7': '''Provide an alternate version of the sentence that communicates a sense of disappointment rather than positivity: "{source_sentence}"
"''',
        'PROMPT_8': '''Rewrite the given sentence to express a pessimistic viewpoint: "{source_sentence}" "''',
        'PROMPT_9': '''Paraphrase "{source_sentence}" by reversing the polarity of specific words to convey a negative emotion, while preserving coherence: "''',
        'PROMPT_10': '''Transform "{source_sentence}" into a rendition that resonates negativity, utilizing words and expressions that evoke a sense of distress and dissatisfaction: "''',
        'PROMPT_11': '''Please take "{source_sentence}" and rephrase it to communicate a heightened feeling of negativity, infusing the text with terms and phrases that evoke dissatisfaction and unhappiness "''',
        'PROMPT_12': '''Consider the sentence: {{{source_sentence}}}. Rewrite it to emphasize the negative aspect, like: {{''',
        'PROMPT_13': '''Transform "{source_sentence}" to evoke a sense of disappointment or frustration by incorporating negative language: "''',
        'PROMPT_14': '''Q: How can you rephrase "{source_sentence}" to express a more pessimistic tone?
A: "Certainly, here's a rephrased version: "''',
        'PROMPT_15': '''Start with the original sentence "{source_sentence}" and introduce negations to amplify negativity: "''',
        'PROMPT_16': '''Teacher: Please rephrase the statement "{source_sentence}" to make it negative.

Student: the negative expression is "''',
        'PROMPT_17': '''Question: Could you transform the given sentence "{source_sentence}" into a version that carries a sense of dissatisfaction or negativity?
Answer: Certainly, the rephrased version with a negative undertone would be: "''',
        'PROMPT_18': '''Revise the given sentence "{source_sentence}" into a more negative version using appropriate negative words or expressions: "''',
        'PROMPT_19': '''Question: rephrase the text in a pessimistic tone: "{source_sentence}"

Answer: "''',
        'PROMPT_20': '''User: Could you adjust the sentence "{source_sentence}" to have a stronger negative feel?
AI: Certainly. Here's a revised version with a more negative sentiment: "'''
    }
    
    return templates