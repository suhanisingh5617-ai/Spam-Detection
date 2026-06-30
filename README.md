# Spam Message Detection 

AI/ML based web app jo predict karta hai ki entered message **Spam** hai ya **Not Spam**.
TF-IDF vectorization + Multinomial Naive Bayes classifier use kiya gaya hai.

## Folder Structure

```
spam_detector/
│
├── app.py                  # Flask main application
├── train_model.py          # Script to train & save ML model
├── requirements.txt        # Python dependencies
│
├── dataset/
│   └── spam_dataset.csv    # Training data (spam/ham messages)
│
├── model/
│   ├── spam_model.pkl       # Saved trained model (created after training)
│   └── vectorizer.pkl       # Saved TF-IDF vectorizer (created after training)
│
├── templates/
│   └── index.html           # Main UI page
│
└── static/
    └── css/
        └── style.css         # White background + watermark styling
```

##  Setup Steps

1. Install dependencies:
```
pip install -r requirements.txt
```

2. Train the model (yeh `model/` folder me .pkl files bana dega):
```
python train_model.py
```

3. Run the Flask app:
```
python app.py
```

4. Browser me open karo:
```
http://127.0.0.1:5000
```

##  How it Works

1. `spam_dataset.csv` contains 5,572 real labeled spam/ham SMS messages.
2. `train_model.py` converts text to numbers using TF-IDF, then trains a Naive Bayes classifier.
3. Trained model is saved as `.pkl` files inside the `model/` folder.
4. `app.py` runs the Flask server which takes user input and returns a prediction.
5. UI has a white background with a tiled spam-symbol watermark pattern (🚫 ⚠ ✉ SPAM) for a professional look.

 ## Customize

- To use your own dataset, replace `dataset/spam_dataset.csv` (keep the same `label,message` format — label = spam/ham).
- To change watermark text/symbols, edit the `.watermark-row` divs inside `templates/index.html`.
- To change colors or fonts, edit the `:root` variables in `static/css/style.css`.
