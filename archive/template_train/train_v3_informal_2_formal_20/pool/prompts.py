def get_templates():
    '''
    Return a dictionary of templates.
    '''
    templates = {
        'PROMPT_1': '''Q: How can you rewrite the following informal sentence into a formal tone: "{source_sentence}"
A:"''',
        'PROMPT_2': '''User: Can you help me rephrase this informal text into a more formal tone? "{source_sentence}"
Assistant: Of course! Here's a more formal version: "''',
        'PROMPT_3': '''Please provide a more formal version of the following informal sentence: "{source_sentence}" "''',   
        'PROMPT_4': '''You come across an informal sentence that needs to be rewritten formally: "{source_sentence}" How would you transform this sentence into a more formal tone? "''',
        'PROMPT_5': '''Question: What is the formal equivalent of the informal sentence "{source_sentence}"
Answer: "''',
        'PROMPT_6': '''Here is a text, which is informal: {{{source_sentence}}} Here is a rewrite of the text, which is more formal: {{''',
        'PROMPT_7': '''Reconstruct the following sentence more grammatical: "{source_sentence}"
"''',
        'PROMPT_8': '''Q: Can you help me correct the spelling and grammar errors in the following text? {{{source_sentence}}}
A: {{''',
        'PROMPT_9': '''Please fixing the spelling and grammar mistakes in the following paragraph: {{{source_sentence}}} {{''',
        'PROMPT_10': '''Phrase: "{source_sentence}"

Assistant: I see a grammar error in your phrase. Here's the corrected version: "''',
        'PROMPT_11': '''Your task is to convert an informal sentence into a formal one. Start with the phrase: "{source_sentence}". Create an alternative sentence that exhibits a higher degree of formality: "''',
        'PROMPT_12': '''Begin with the following text: {{{source_sentence}}}. Provide an alternative version of the sentence that conveys a greater level of formality {{''',
        'PROMPT_13': '''Could you assist me in rectifying the spelling and grammar mistakes in the subsequent comment? "{source_sentence}"
Response: "''',
        'PROMPT_14': '''Please complete the following sentence, correcting any spelling, grammar, or informal expressions "{source_sentence}"

Correction: "''',
        'PROMPT_15': '''Please review the sentence below and revise it to eliminate any slang, abbreviations, spelling mistakes, grammatical errors, or other informal expressions: {{{source_sentence}}} -> {{''',
        'PROMPT_16': '''Imagine you are an editor who has been assigned the task of polishing a forum comment to make it more professional and error-free. Rewrite the following sentence, correcting any slang, abbreviations, misspellings, and grammar mistakes: "{source_sentence}"
"''',
        'PROMPT_17': '''Task: Compare the given sentence with a corrected version, ensuring that all informal expressions, slang, abbreviations, spelling errors, and grammatical mistakes are addressed. Provide both the original and revised sentences:
Original: "{source_sentence}"
Revised: "''',
        'PROMPT_18': '''Refine the comment below to make it more polished and professional: "{source_sentence}"
"''',
        'PROMPT_19': '''Person A: Hey, could you help me fix the errors in this sentence? I want it to be more formal and free from any slang, abbreviations, spelling mistakes, and grammar errors. Here it is: "{source_sentence}"

Person B: Sure, I'd be happy to assist you! Let me provide you with an improved version: "''',
#         'PROMPT_19': '''Person A: Hey, could you help me fix the errors in this sentence? I want it to be more formal and free from any slang, abbreviations, spelling mistakes, and grammar errors. Here it is: "{source_sentence}"

# Person B: Sure, I'd be happy to assist you! Let me provide you with an improved version."''',
        'PROMPT_20': '''Here's a comment {{{source_sentence}}} Here's its paraphrasing, which is more professional: {{''',
        }
    
    return templates