"""
train_model.py
----------------
Spam Message Detection - Model Training Script
Uses TF-IDF Vectorization + Multinomial Naive Bayes Classifier
"""

import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------
# 1. Load Dataset
# ---------------------------
DATA_PATH = os.path.join("dataset", "spam_dataset.csv")
df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully")
print(df['label'].value_counts())

# ---------------------------
# 2. Preprocess Labels
# ---------------------------
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['message']
y = df['label_num']

# ---------------------------
# 3. Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# 4. TF-IDF Vectorization
# ---------------------------
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------------------
# 5. Train Classifier
# ---------------------------
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# ---------------------------
# 6. Evaluate Model
# ---------------------------
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------------------
# 7. Save Model & Vectorizer
# ---------------------------
os.makedirs("model", exist_ok=True)

with open(os.path.join("model", "spam_model.pkl"), "wb") as f:
    pickle.dump(model, f)

with open(os.path.join("model", "vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel and Vectorizer saved successfully in 'model/' folder!")