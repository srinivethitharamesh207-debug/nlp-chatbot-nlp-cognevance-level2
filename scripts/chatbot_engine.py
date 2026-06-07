"""
chatbot_engine.py
-----------------
Core inference engine for the NLP Chatbot.

Responsibilities:
    - Load trained model and preprocessing artifacts
    - Preprocess user input
    - Predict intent using the trained model
    - Generate an appropriate response
    - Maintain conversation context
"""

import os
import sys
import json
import pickle
import random
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from nlp_preprocessing import bag_of_words

# -------------------------------------------------------
# Configuration
# -------------------------------------------------------
INTENTS_PATH    = os.path.join(os.path.dirname(__file__), '..', 'data', 'intents.json')
MODELS_PATH     = os.path.join(os.path.dirname(__file__), '..', 'models')
VOCAB_PATH      = os.path.join(MODELS_PATH, 'vocabulary.pkl')
TAGS_PATH       = os.path.join(MODELS_PATH, 'tags.pkl')
MODEL_PATH_H5   = os.path.join(MODELS_PATH, 'chatbot_model.h5')
MODEL_PATH_SKL  = os.path.join(MODELS_PATH, 'chatbot_model_sklearn.pkl')
SKL_FLAG        = os.path.join(MODELS_PATH, 'use_sklearn.flag')

CONFIDENCE_THRESHOLD = 0.65  # Minimum confidence to accept a prediction


# -------------------------------------------------------
# Load Artifacts
# -------------------------------------------------------
def load_artifacts():
    """
    Loads vocabulary, tags, intents, and the trained model.

    Returns:
        dict: Dictionary containing model, vocabulary, tags, and intents data.
    """
    with open(VOCAB_PATH, 'rb') as f:
        vocabulary = pickle.load(f)
    with open(TAGS_PATH, 'rb') as f:
        tags = pickle.load(f)
    with open(INTENTS_PATH, 'r') as f:
        intents = json.load(f)

    # Determine which model to load
    use_sklearn = os.path.exists(SKL_FLAG)

    if use_sklearn:
        with open(MODEL_PATH_SKL, 'rb') as f:
            model = pickle.load(f)
        model_type = 'sklearn'
    else:
        try:
            from tensorflow.keras.models import load_model
            model = load_model(MODEL_PATH_H5)
            model_type = 'keras'
        except Exception:
            with open(MODEL_PATH_SKL, 'rb') as f:
                model = pickle.load(f)
            model_type = 'sklearn'

    return {
        'model': model,
        'model_type': model_type,
        'vocabulary': vocabulary,
        'tags': tags,
        'intents': intents
    }


# -------------------------------------------------------
# Intent Prediction
# -------------------------------------------------------
def predict_intent(user_input: str, artifacts: dict) -> tuple:
    """
    Predicts the intent of a user message.

    Args:
        user_input (str): Raw user message.
        artifacts (dict): Loaded model and preprocessing artifacts.

    Returns:
        tuple: (predicted_tag, confidence_score)
    """
    model      = artifacts['model']
    model_type = artifacts['model_type']
    vocabulary = artifacts['vocabulary']
    tags       = artifacts['tags']

    # Create Bag of Words vector
    bow = bag_of_words(user_input, vocabulary)
    bow = bow.reshape(1, -1)

    if model_type == 'keras':
        predictions = model.predict(bow, verbose=0)[0]
        tag_idx     = np.argmax(predictions)
        confidence  = float(predictions[tag_idx])
    else:
        predictions = model.predict_proba(bow)[0]
        tag_idx     = np.argmax(predictions)
        confidence  = float(predictions[tag_idx])

    predicted_tag = tags[tag_idx]
    return predicted_tag, confidence


# -------------------------------------------------------
# Response Generation
# -------------------------------------------------------
def generate_response(tag: str, confidence: float, intents: dict) -> str:
    """
    Generates a response based on the predicted intent tag.

    Args:
        tag (str): Predicted intent tag.
        confidence (float): Model confidence score.
        intents (dict): Full intents dictionary.

    Returns:
        str: Response string selected randomly from matching intent responses.
    """
    if confidence < CONFIDENCE_THRESHOLD:
        fallback_responses = [
            "I'm not quite sure I understand. Could you rephrase that?",
            "Hmm, I didn't get that. Can you say it differently?",
            "I'm still learning! Could you ask in another way?",
            "That's a bit unclear to me. Can you elaborate?"
        ]
        return random.choice(fallback_responses)

    for intent in intents['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])

    return "I'm not sure how to respond to that. Can you try asking something else?"


# -------------------------------------------------------
# Main Chat Function
# -------------------------------------------------------
def get_bot_response(user_input: str, artifacts: dict) -> dict:
    """
    Full pipeline: input -> preprocess -> predict -> respond.

    Args:
        user_input (str): User's message.
        artifacts (dict): Preloaded model artifacts.

    Returns:
        dict: {
            'response'  : str,
            'intent'    : str,
            'confidence': float
        }
    """
    if not user_input.strip():
        return {
            'response'  : "Please type something so I can help you!",
            'intent'    : 'empty',
            'confidence': 0.0
        }

    tag, confidence = predict_intent(user_input, artifacts)
    response = generate_response(tag, confidence, artifacts['intents'])

    return {
        'response'  : response,
        'intent'    : tag,
        'confidence': round(confidence * 100, 2)
    }


# -------------------------------------------------------
# CLI Testing Mode
# -------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("NLPBot - Loading model artifacts...")
    print("=" * 60)

    try:
        arts = load_artifacts()
        print(f"Model type  : {arts['model_type']}")
        print(f"Vocabulary  : {len(arts['vocabulary'])} words")
        print(f"Intent tags : {arts['tags']}")
        print("\nChatbot ready! Type 'quit' to exit.\n")

        while True:
            user_msg = input("You: ").strip()
            if user_msg.lower() in ['quit', 'exit', 'q']:
                print("Bot: Goodbye! Have a great day!")
                break
            result = get_bot_response(user_msg, arts)
            print(f"Bot: {result['response']}")
            print(f"     [Intent: {result['intent']} | Confidence: {result['confidence']}%]\n")

    except FileNotFoundError:
        print("[ERROR] Model artifacts not found.")
        print("        Please run 'python scripts/train_model.py' first.")
