# How to Run the Sentiment Analysis App

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

### 3. Open in Browser
Once the server starts, open your browser and go to:
```
http://localhost:5000
```

## Prerequisites
- Python 3.8 or higher
- All dependencies from `requirements.txt`

## What You'll See
- Beautiful animated UI with gradient backgrounds
- Two model performance images (confusion matrix & training curves)
- Text input box to analyze sentiment
- Results showing Positive/Negative sentiment with confidence scores

## Troubleshooting

### If images don't show:
Make sure `confusion_matrix.png` and `training_curves.png` exist in the `static/` folder.

### If you get import errors:
Make sure all dependencies are installed:
```bash
pip install flask tensorflow numpy joblib pandas scikit-learn matplotlib seaborn
```

### If port 5000 is already in use:
Set a different port:
```bash
PORT=8080 python app.py
```
Then access at `http://localhost:8080`

