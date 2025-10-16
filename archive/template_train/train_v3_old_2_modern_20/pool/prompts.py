def get_templates():
    '''
    Return a dictionary of templates.
    '''
    templates = {
        'PROMPT_1': '''In Shakespeare's play, the line {{{source_sentence}}} can be written in modern English as {{''',
        'PROMPT_2': '''TASK: Translate the following passage from Shakespeare's play to modern English.

PASSAGE:
"{source_sentence}"

TRANSLATION:
"''',
        'PROMPT_3': '''"{source_sentence}" In easier language, it means: "''',
        'PROMPT_4': '''Shakespeare said: "{source_sentence}"
Explanation in modern English as: "''',     
        'PROMPT_5': '''Here is a text, which is Shakespearean: {{{source_sentence}}} Here is a rewrite of the text, which is more modern: {{''',
        'PROMPT_6': '''Teacher: How to translate this quote "{source_sentence}" from Shakespeare into modern language?

Student: the Answer is "''',
        'PROMPT_7': '''Please rewrite the following Shakespearean sentence using modern English words:
"{source_sentence}"
Rewritten sentence: "''',
        'PROMPT_8': '''Rewrite the sentence from Shakespeare's play {{{source_sentence}}} with common words and simple sentence structure: {{''',
        'PROMPT_9': '''Can you transform the following sentence from a Shakespearean play into modern English? Use common words and make the sentence structure easier to understand: "{source_sentence}"
"''',
        'PROMPT_10': '''Character A: "Hey, can you translate this line from Shakespeare's play for me? It goes like this: {{{source_sentence}}}."
Character B: "Sure! Let me rephrase that in modern English {{''',
        'PROMPT_11': '''Here is a sentece "{source_sentence}" How would you express the same idea using simpler language and straightforward sentence construction?
"''',
        'PROMPT_12': '''Question: What is the modern English translation of the line from Shakespeare's play "{source_sentence}"
Answer: The line "{source_sentence}" from Shakespeare's play can be translated into modern English as "''',
        'PROMPT_13': '''Compare and contrast the sentence from Shakespeare's play "{source_sentence}" with a modern English translation "''',
        'PROMPT_14': '''Person A: Hey, have you heard this sentence from Shakespeare's play "{source_sentence}"? It's quite a mouthful!
Person B: Really? Can you give me a simpler version?
Person A: Sure! Instead of "{source_sentence}", it can be rewritten as "''',
        'PROMPT_15': '''Imagine you're translating a scene from a Shakespearean play into modern English. Rewrite the following sentence from the play "{source_sentence}" using everyday language and straightforward sentence structure. How would you translate it?
"''',
        'PROMPT_16': '''Rephrase the original sentence {{{source_sentence}}} using simpler words and sentence structure, and then provide the modern translation {{''',
        'PROMPT_17': '''Provide a modern equivalent for the Shakespearean phrase "{source_sentence}"
"''',
        'PROMPT_18': '''{{{source_sentence}}} Write a modern-day adaptation of this famous Shakespearean sentence: {{''',
        'PROMPT_19': '''You are a language consultant helping a high school student understand Shakespeare's play. The student is struggling with the following line: "{source_sentence}" Write a simplified explanation of the line for the student, using modern English: "''',
        'PROMPT_20': '''TASK: Complete the following sentence by replacing the over time Shakespearean word with a modern English equivalent:
"{source_sentence}"

Sentence:"''',
}
        

    return templates