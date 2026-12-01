import nltk
# nltk.download('punkt'). Processes natural language
import numpy as np
# Used for numerical data
from nltk.stem.porter import PorterStemmer
stemmer = PorterStemmer()
# Reduces words to their root form

def tokenize(sentence):
    # Break a sentence into individual words
    return nltk.word_tokenize(sentence, preserve_line=True)

def stem(word):
    # Converts word to their root form
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, words):
    """
    Example:
    tokenized_sentence = 'Hello, I love projects'
    sentence_words = ['Hello', ',', 'I', 'love', 'projects']
    words = ['hello', 'project', 'python']
    bag = [1, 1, 0]
    
    """
    sentence_words = []

    # Convert words to their root forms
    for word in tokenized_sentence:
        sentence_words.append(stem(word))

    # Create a list of zeros
    bag = [0] * len(words)

    # Check which vocabulary words appear in the sentence
    for i, word in enumerate(words):
        if word in sentence_words:
            bag[i] = 1

    return np.array(bag, dtype=np.float32)