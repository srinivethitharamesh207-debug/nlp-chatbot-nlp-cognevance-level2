# NLPBot - AI Chatbot using Natural Language Processing

**Level 2 Intermediate Project | Cognevance Internship**

A fully functional intelligent chatbot built from scratch using Python and Natural Language Processing techniques. The system performs intent recognition on user messages and generates contextually appropriate responses using a trained neural network classifier.

---

## Project Overview

NLPBot is an end-to-end conversational AI system that demonstrates the practical application of NLP concepts including tokenization, stemming, lemmatization, and Bag of Words feature extraction. The chatbot is served through a Flask web application with a clean, responsive user interface.

The project covers the complete machine learning pipeline: data collection, text preprocessing, model training, inference, and deployment.

---

## Project Structure

```
nlp_chatbot/
│
├── app.py                        Flask web application entry point
│
├── data/
│   └── intents.json              Training dataset with 20 intent categories
│
├── scripts/
│   ├── nlp_preprocessing.py      NLP text preprocessing pipeline
│   ├── train_model.py            Model training script (TF/sklearn)
│   └── chatbot_engine.py         Inference engine for intent prediction
│
├── models/
│   ├── chatbot_model.h5          Trained Keras model (after training)
│   ├── chatbot_model_sklearn.pkl Fallback sklearn model (after training)
│   ├── vocabulary.pkl            Serialized vocabulary list
│   └── tags.pkl                  Serialized intent tags list
│
├── templates/
│   └── index.html                Flask HTML chatbot interface
│
├── requirements.txt              Python dependencies
└── README.md                     Project documentation
```

---

## Technologies Used

| Category | Tool / Library |
|---|---|
| Language | Python 3.10+ |
| NLP | NLTK (tokenization, stemming, lemmatization, stopwords) |
| ML Framework | TensorFlow/Keras (primary), scikit-learn (fallback) |
| Web Framework | Flask |
| Data Format | JSON (intents dataset) |
| Serialization | Pickle |
| Frontend | HTML, CSS, JavaScript (vanilla) |

---

## NLP Pipeline

The preprocessing pipeline transforms raw user input through the following stages:

```
Raw Input
   |
   v
Tokenization       (word_tokenize via NLTK)
   |
   v
Lowercase          (normalize text)
   |
   v
Punctuation Removal
   |
   v
Stopword Removal   (NLTK English stopwords corpus)
   |
   v
Stemming           (Porter Stemmer)
   |
   v
Bag of Words       (binary vector over vocabulary)
   |
   v
Neural Network     (Dense 128 -> 64 -> Softmax)
   |
   v
Intent Tag + Confidence Score
   |
   v
Response Selected from Matching Intent
```

---

## Model Architecture

The chatbot uses a Multi-Layer Perceptron (MLP) trained on labeled intent patterns.

```
Input Layer:  Bag of Words vector (vocabulary_size,)
              |
Dense(128)  + ReLU + Dropout(0.5)
              |
Dense(64)   + ReLU + Dropout(0.5)
              |
Output Layer: Dense(num_intents) + Softmax
```

**Training:**
- Optimizer: SGD with Nesterov momentum
- Loss: Categorical Cross-Entropy
- Epochs: Up to 200 with Early Stopping
- Confidence Threshold: 0.65 (below this, a fallback response is used)

**Fallback:** If TensorFlow is unavailable, the system automatically trains and uses a `scikit-learn MLPClassifier` with identical architecture.

---

## Dataset

The training dataset (`data/intents.json`) contains **20 intent categories** with multiple pattern variations per intent.

| Intent Tag | Description |
|---|---|
| greeting | Hello, Hi, Hey |
| goodbye | Bye, See you, Farewell |
| thanks | Thank you, Much appreciated |
| about | What are you, Who made you |
| help | I need help, Support |
| nlp | What is NLP, Explain NLP |
| python | Python programming, Python for AI |
| machine_learning | What is ML, Deep learning |
| motivate | I need motivation, Inspire me |
| study | Study tips, How to concentrate |
| jokes | Tell me a joke, Make me laugh |
| weather | What is the weather today |
| food | I am hungry, Food suggestions |
| news | Latest news, Current events |
| time | What time is it |
| age | How old are you |
| name | What is your name |
| compliment | You are awesome, Nice job |
| insult | You are useless, Bad bot |
| hours | Are you available 24/7 |

---

## Setup and Installation

### Prerequisites

- Python 3.10 or higher
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/srinivethitharamesh207-debug/nlp-chatbot.git
cd nlp-chatbot
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download NLTK Data

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt_tab')"
```

### Step 4: Run Preprocessing Demo (Optional)

```bash
python scripts/nlp_preprocessing.py
```

### Step 5: Train the Model

```bash
cd nlp_chatbot
python scripts/train_model.py
```

This generates the trained model files inside the `models/` directory.

### Step 6: Launch the Flask Application

```bash
python app.py
```

Open your browser and visit: `http://127.0.0.1:5000`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Chatbot web interface |
| POST | /chat | Send message, receive response |
| GET | /health | Model health check |
| GET | /intents | List all intent tags |

**POST /chat - Request:**

```json
{
  "message": "What is NLP?"
}
```

**POST /chat - Response:**

```json
{
  "response": "NLP stands for Natural Language Processing - it's how computers understand human language.",
  "intent": "nlp",
  "confidence": 94.37,
  "timestamp": "14:32:05"
}
```

---

## Testing the Chatbot

**Via Web UI:** Type messages directly in the browser interface.

**Via CLI:**
```bash
python scripts/chatbot_engine.py
```

**Via curl:**
```bash
curl -X POST http://127.0.0.1:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello there"}'
```

---

## Key Features

- Full NLP preprocessing pipeline with tokenization, stemming, and Bag of Words encoding
- Neural network intent classifier with confidence scoring
- Graceful fallback response when confidence is below threshold
- 20 intent categories covering general conversation, education, and information queries
- Responsive dark-themed web interface built with Flask
- REST API with JSON responses for easy integration
- Dual model support (TensorFlow/Keras with scikit-learn fallback)
- Conversation metadata displayed (intent tag and confidence score per message)

---

## Possible Improvements

- Integrate a sequence model (LSTM or Transformer) for context-aware responses
- Add Named Entity Recognition (NER) using spaCy
- Connect to external APIs (weather, news, Wikipedia) for live data
- Expand dataset with domain-specific intents
- Add multi-language support
- Deploy to a cloud platform (Render, Railway, or AWS)

---

## Author

**Srinivethitha R**
B.E. - Artificial Intelligence and Data Science
Cognevance Internship - Level 2 Project

GitHub: [srinivethitharamesh207-debug](https://github.com/srinivethitharamesh207-debug)

---

## License

This project is submitted as part of the Cognevance Internship Program (Level 2 - Intermediate).
