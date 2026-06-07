"""
app.py
------
Flask Web Application for the NLP Chatbot.

Routes:
    GET  /          -> Renders chatbot UI
    POST /chat      -> Accepts user message, returns JSON response
    GET  /health    -> Health check endpoint
    GET  /intents   -> Lists all available intent tags

Run:
    python app.py
    Visit: http://127.0.0.1:5000
"""

import os
import sys
from datetime import datetime
from flask import Flask, render_template, request, jsonify

# Add scripts directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'scripts'))
from chatbot_engine import load_artifacts, get_bot_response

# -------------------------------------------------------
# Flask App Initialization
# -------------------------------------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = 'nlpbot-secret-key-2024'

# Load model artifacts at startup
print("[INFO] Loading chatbot model artifacts...")
try:
    ARTIFACTS = load_artifacts()
    print(f"[INFO] Model loaded successfully. Type: {ARTIFACTS['model_type']}")
except FileNotFoundError:
    print("[ERROR] Model not found. Please run 'python scripts/train_model.py' first.")
    ARTIFACTS = None


# -------------------------------------------------------
# Routes
# -------------------------------------------------------

@app.route('/')
def index():
    """Serves the chatbot web interface."""
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    """
    Accepts a user message via POST request and returns a chatbot response.

    Request Body (JSON):
        { "message": "Hello" }

    Response (JSON):
        {
            "response"   : "Hi there! How can I help?",
            "intent"     : "greeting",
            "confidence" : 95.23,
            "timestamp"  : "14:32:05"
        }
    """
    if ARTIFACTS is None:
        return jsonify({
            'response'  : 'Chatbot model is not loaded. Please train the model first.',
            'intent'    : 'error',
            'confidence': 0.0,
            'timestamp' : datetime.now().strftime('%H:%M:%S')
        }), 503

    data       = request.get_json()
    user_input = data.get('message', '').strip()

    if not user_input:
        return jsonify({
            'response'  : 'Please enter a message.',
            'intent'    : 'empty',
            'confidence': 0.0,
            'timestamp' : datetime.now().strftime('%H:%M:%S')
        })

    result = get_bot_response(user_input, ARTIFACTS)
    result['timestamp'] = datetime.now().strftime('%H:%M:%S')

    return jsonify(result)


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status'     : 'ok' if ARTIFACTS else 'model_not_loaded',
        'model_type' : ARTIFACTS['model_type'] if ARTIFACTS else None,
        'vocab_size' : len(ARTIFACTS['vocabulary']) if ARTIFACTS else 0,
        'num_intents': len(ARTIFACTS['tags']) if ARTIFACTS else 0,
        'timestamp'  : datetime.now().isoformat()
    })


@app.route('/intents', methods=['GET'])
def list_intents():
    """Returns all available intent tags."""
    if ARTIFACTS is None:
        return jsonify({'error': 'Model not loaded'}), 503
    return jsonify({'intents': ARTIFACTS['tags']})


# -------------------------------------------------------
# Run
# -------------------------------------------------------
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  NLPBot - AI Chatbot with Flask")
    print("=" * 60)
    print("  Visit: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
