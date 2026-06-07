"""
nlp_preprocessing.py
--------------------
NLP Preprocessing Pipeline for the AI Chatbot.
Handles tokenization, stemming, lemmatization, stopword removal,
and feature extraction (Bag of Words).

Libraries: NLTK, string, numpy
"""

import json
import string
import pickle
import numpy as np
import nltk

# Download required NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# Initialize NLP tools
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


# -------------------------------------------------------
# Step 1: Tokenization
# -------------------------------------------------------
def tokenize(sentence: str) -> list:
    """
    Converts a sentence string into a list of lowercase word tokens.

    Args:
        sentence (str): Raw input text.

    Returns:
        list: List of word tokens in lowercase.

    Example:
        tokenize("Hello, how are you?")
        -> ['hello', ',', 'how', 'are', 'you', '?']
    """
    return word_tokenize(sentence.lower())


# -------------------------------------------------------
# Step 2: Remove Punctuation
# -------------------------------------------------------
def remove_punctuation(tokens: list) -> list:
    """
    Filters out punctuation characters from a token list.

    Args:
        tokens (list): List of word tokens.

    Returns:
        list: Tokens with all punctuation removed.
    """
    return [token for token in tokens if token not in string.punctuation]


# -------------------------------------------------------
# Step 3: Remove Stopwords
# -------------------------------------------------------
def remove_stopwords(tokens: list) -> list:
    """
    Removes common English stopwords from a token list.

    Args:
        tokens (list): List of word tokens.

    Returns:
        list: Tokens with stopwords removed.

    Example:
        ['i', 'am', 'feeling', 'good'] -> ['feeling', 'good']
    """
    return [token for token in tokens if token not in stop_words]


# -------------------------------------------------------
# Step 4: Stemming
# -------------------------------------------------------
def stem_tokens(tokens: list) -> list:
    """
    Applies Porter Stemming to reduce words to their root form.

    Args:
        tokens (list): List of cleaned tokens.

    Returns:
        list: Stemmed tokens.

    Example:
        ['running', 'flies', 'happily'] -> ['run', 'fli', 'happili']
    """
    return [stemmer.stem(token) for token in tokens]


# -------------------------------------------------------
# Step 5: Lemmatization
# -------------------------------------------------------
def lemmatize_tokens(tokens: list) -> list:
    """
    Applies WordNet Lemmatization to get meaningful root words.

    Args:
        tokens (list): List of tokens.

    Returns:
        list: Lemmatized tokens.

    Example:
        ['running', 'better', 'flies'] -> ['running', 'good', 'fly']
    """
    return [lemmatizer.lemmatize(token) for token in tokens]


# -------------------------------------------------------
# Step 6: Full Preprocessing Pipeline
# -------------------------------------------------------
def preprocess(sentence: str, use_stemming: bool = True) -> list:
    """
    Full NLP preprocessing pipeline.

    Steps:
        1. Tokenize
        2. Remove punctuation
        3. Remove stopwords
        4. Stem OR Lemmatize tokens

    Args:
        sentence (str): Raw input sentence.
        use_stemming (bool): If True, apply stemming. Else, apply lemmatization.

    Returns:
        list: Fully preprocessed tokens.
    """
    tokens = tokenize(sentence)
    tokens = remove_punctuation(tokens)
    tokens = remove_stopwords(tokens)
    if use_stemming:
        tokens = stem_tokens(tokens)
    else:
        tokens = lemmatize_tokens(tokens)
    return tokens


# -------------------------------------------------------
# Step 7: Bag of Words Encoding
# -------------------------------------------------------
def bag_of_words(sentence: str, vocabulary: list) -> np.ndarray:
    """
    Converts a preprocessed sentence into a Bag of Words vector.

    Each position in the vector corresponds to a word in the vocabulary.
    A 1 is placed where the word appears in the sentence.

    Args:
        sentence (str): Raw input sentence.
        vocabulary (list): Full vocabulary list (from training data).

    Returns:
        np.ndarray: Binary vector of shape (len(vocabulary),)

    Example:
        vocabulary = ['hello', 'help', 'bye']
        sentence   = "Hello there"
        -> np.array([1, 0, 0])
    """
    tokens = preprocess(sentence)
    bow = np.zeros(len(vocabulary), dtype=np.float32)
    for idx, word in enumerate(vocabulary):
        if word in tokens:
            bow[idx] = 1.0
    return bow


# -------------------------------------------------------
# Step 8: Build Vocabulary from Intents
# -------------------------------------------------------
def build_vocabulary(intents_path: str) -> tuple:
    """
    Reads the intents JSON file and builds:
        - vocabulary: sorted list of all unique stemmed words
        - tags: list of all intent tags
        - documents: list of (tokens, tag) pairs for training

    Args:
        intents_path (str): Path to intents.json file.

    Returns:
        tuple: (vocabulary, tags, documents)
    """
    with open(intents_path, 'r') as f:
        data = json.load(f)

    vocabulary = []
    tags = []
    documents = []

    for intent in data['intents']:
        tag = intent['tag']
        if tag not in tags:
            tags.append(tag)

        for pattern in intent['patterns']:
            tokens = preprocess(pattern)
            vocabulary.extend(tokens)
            documents.append((tokens, tag))

    vocabulary = sorted(set(vocabulary))
    tags = sorted(set(tags))

    return vocabulary, tags, documents


# -------------------------------------------------------
# Step 9: Save Preprocessing Artifacts
# -------------------------------------------------------
def save_artifacts(vocabulary: list, tags: list, path: str = 'models/') -> None:
    """
    Saves vocabulary and tags as pickle files for use during inference.

    Args:
        vocabulary (list): List of vocabulary words.
        tags (list): List of intent tags.
        path (str): Directory path to save pickle files.
    """
    import os
    os.makedirs(path, exist_ok=True)
    with open(path + 'vocabulary.pkl', 'wb') as f:
        pickle.dump(vocabulary, f)
    with open(path + 'tags.pkl', 'wb') as f:
        pickle.dump(tags, f)
    print(f"[INFO] Vocabulary ({len(vocabulary)} words) and Tags ({len(tags)}) saved to '{path}'.")


# -------------------------------------------------------
# Demo Run
# -------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("NLP PREPROCESSING PIPELINE - DEMO")
    print("=" * 60)

    sample = "Hello! How can you help me with machine learning?"
    print(f"\nOriginal Sentence  : {sample}")
    print(f"Tokenized          : {tokenize(sample)}")
    print(f"No Punctuation     : {remove_punctuation(tokenize(sample))}")
    cleaned = remove_stopwords(remove_punctuation(tokenize(sample)))
    print(f"No Stopwords       : {cleaned}")
    print(f"Stemmed            : {stem_tokens(cleaned)}")
    print(f"Lemmatized         : {lemmatize_tokens(cleaned)}")
    print(f"Full Pipeline      : {preprocess(sample)}")

    print("\n--- Building Vocabulary from intents.json ---")
    vocab, tags, docs = build_vocabulary('data/intents.json')
    print(f"Vocabulary Size : {len(vocab)}")
    print(f"Intent Tags     : {tags}")
    print(f"Total Patterns  : {len(docs)}")

    bow = bag_of_words("Tell me about machine learning", vocab)
    print(f"\nBag of Words vector (first 20 dims): {bow[:20]}")
    print(f"Non-zero positions: {np.where(bow == 1)[0].tolist()}")

    save_artifacts(vocab, tags)
    print("\n[DONE] Preprocessing pipeline complete.")
