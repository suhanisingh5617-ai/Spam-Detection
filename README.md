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

##  How it works

1. `spam_dataset.csv` me labeled spam/ham messages hain.
2. `train_model.py` TF-IDF se text ko numbers me convert karta hai, fir Naive Bayes classifier train karta hai.
3. Trained model `model/` folder me `.pkl` files ke form me save hota hai.
4. `app.py` Flask server chalata hai jo user ka message le kar prediction deta hai.
5. UI white background pe hai with halka spam-symbol watermark pattern (🚫 ⚠ ✉ SPAM) tiled background me — professional look ke liye.

##  Customize

- Apna khud ka dataset use karna ho to `dataset/spam_dataset.csv` replace kar do (same `label,message` format rakhna — label = spam/ham).
- Watermark text/symbols change karne ke liye `templates/index.html` me `.watermark-row` divs edit karo.
- Colors/fonts change karne ke liye `static/css/style.css` ke `:root` variables edit karo.