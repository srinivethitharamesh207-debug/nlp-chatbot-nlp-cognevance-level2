"""
train_model.py
--------------
Trains a Neural Network (MLP) chatbot model using intent patterns.

Architecture:
    Input Layer  -> Bag of Words vector (vocabulary size)
    Hidden Layer -> Dense(128) + ReLU + Dropout(0.5)
    Hidden Layer -> Dense(64)  + ReLU + Dropout(0.5)
    Output Layer -> Dense(num_tags) + Softmax

Libraries: TensorFlow/Keras, NumPy, NLTK
"""

import os
import sys
import json
import pickle
import numpy as np
import random

# Add scripts to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from nlp_preprocessing import preprocess, bag_of_words, build_vocabulary, save_artifacts

os.makedirs('models', exist_ok=True)

# -------------------------------------------------------
# Step 1: Load & Parse Intent Data
# -------------------------------------------------------
INTENTS_PATH = 'data/intents.json'

print("[1/6] Loading intent data...")
with open(INTENTS_PATH, 'r') as f:
    intents_data = json.load(f)

vocabulary, tags, documents = build_vocabulary(INTENTS_PATH)
save_artifacts(vocabulary, tags, path='models/')

print(f"      Vocabulary size : {len(vocabulary)}")
print(f"      Intent tags     : {len(tags)}")
print(f"      Training patterns: {len(documents)}")


# -------------------------------------------------------
# Step 2: Prepare Training Data (X, y)
# -------------------------------------------------------
print("[2/6] Preparing training dataset...")

X_train = []
y_train = []

for (tokens, tag) in documents:
    bow = np.zeros(len(vocabulary), dtype=np.float32)
    for word in tokens:
        if word in vocabulary:
            bow[vocabulary.index(word)] = 1.0
    X_train.append(bow)

    label = np.zeros(len(tags), dtype=np.float32)
    label[tags.index(tag)] = 1.0
    y_train.append(label)

# Shuffle training data
combined = list(zip(X_train, y_train))
random.shuffle(combined)
X_train, y_train = zip(*combined)

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"      X shape: {X_train.shape}")
print(f"      y shape: {y_train.shape}")


# -------------------------------------------------------
# Step 3: Build Neural Network Model
# -------------------------------------------------------
print("[3/6] Building Neural Network model...")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.optimizers import SGD
    from tensorflow.keras.callbacks import EarlyStopping

    model = Sequential([
        Dense(128, input_shape=(len(vocabulary),), activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(len(tags), activation='softmax')
    ])

    sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    model.compile(
        loss='categorical_crossentropy',
        optimizer=sgd,
        metrics=['accuracy']
    )

    model.summary()

    # -------------------------------------------------------
    # Step 4: Train the Model
    # -------------------------------------------------------
    print("[4/6] Training model...")

    early_stop = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=200,
        batch_size=8,
        verbose=1,
        callbacks=[early_stop]
    )

    # -------------------------------------------------------
    # Step 5: Save Model
    # -------------------------------------------------------
    print("[5/6] Saving model...")
    model.save('models/chatbot_model.h5')
    print("      Model saved to models/chatbot_model.h5")

    USE_SKLEARN = False

except ImportError:
    print("      [WARN] TensorFlow not found. Falling back to scikit-learn MLP.")
    USE_SKLEARN = True


# -------------------------------------------------------
# Fallback: scikit-learn MLPClassifier
# -------------------------------------------------------
if USE_SKLEARN:
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import LabelEncoder
    import pickle

    # Convert one-hot to class indices
    y_labels = np.argmax(y_train, axis=1)

    print("[3/6] Building scikit-learn MLPClassifier...")
    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=True
    )

    print("[4/6] Training MLPClassifier...")
    clf.fit(X_train, y_labels)

    print("[5/6] Saving sklearn model...")
    with open('models/chatbot_model_sklearn.pkl', 'wb') as f:
        pickle.dump(clf, f)
    print("      Model saved to models/chatbot_model_sklearn.pkl")

    USE_SKLEARN = True

    with open('models/use_sklearn.flag', 'w') as f:
        f.write("true")


# -------------------------------------------------------
# Step 6: Evaluate
# -------------------------------------------------------
print("[6/6] Evaluating model on training data...")

if not USE_SKLEARN:
    loss, acc = model.evaluate(X_train, y_train, verbose=0)
    print(f"      Training Loss     : {loss:.4f}")
    print(f"      Training Accuracy : {acc * 100:.2f}%")
else:
    from sklearn.metrics import accuracy_score, classification_report
    y_pred = clf.predict(X_train)
    y_true = np.argmax(y_train, axis=1)
    acc = accuracy_score(y_true, y_pred)
    print(f"      Training Accuracy : {acc * 100:.2f}%")
    print("\n      Classification Report:")
    target_names = [tags[i] for i in range(len(tags))]
    print(classification_report(y_true, y_pred, target_names=target_names))

print("\n[DONE] Training complete! Model and artifacts saved in 'models/'.")
print("       Run 'python app.py' to launch the chatbot.")
