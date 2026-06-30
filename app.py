"""
app.py
-------
Flask web application for Spam Message Detection
Loads trained TF-IDF + Naive Bayes model and predicts
whether a user-entered message is Spam or Not Spam.
"""

from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# ---------------------------
# Load trained model & vectorizer
# ---------------------------
MODEL_PATH = os.path.join("model", "spam_model.pkl")
VECTORIZER_PATH = os.path.join("model", "vectorizer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    user_message = ""

    if request.method == "POST":
        user_message = request.form.get("message", "")

        if user_message.strip() != "":
            # Transform input using saved vectorizer
            message_vector = vectorizer.transform([user_message])

            # Predict class (0 = Ham, 1 = Spam)
            pred = model.predict(message_vector)[0]
            proba = model.predict_proba(message_vector)[0]

            prediction = "Spam" if pred == 1 else "Not Spam"
            confidence = round(max(proba) * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        user_message=user_message
    )


if __name__ == "__main__":
    app.run(debug=True)