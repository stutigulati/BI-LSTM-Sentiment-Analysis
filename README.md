# ✨ Sentiment Analysis Web App

A beautiful, modern web application for sentiment analysis using a deep learning BiLSTM model with attention mechanism. Built with Flask and TensorFlow.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)

## 🎨 Features

- **Modern UI** with vibrant gradients and smooth animations
- **Real-time Sentiment Analysis** using deep learning
- **BiLSTM + Attention Model** trained on Sentiment140 dataset
- **Beautiful Visualizations** showing model performance
- **Confidence Scores** with animated progress bars
- **Responsive Design** that works on all devices

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   cd YOUR_REPO_NAME
   ```

2. **Create and activate virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Open in browser**
   - Navigate to: `http://localhost:8080`
   - Or use the port shown in the terminal output

## 📋 Requirements

- flask >= 3.0.0
- tensorflow >= 2.12.0
- numpy >= 1.24.0
- joblib >= 1.2.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.8.0
- seaborn >= 0.13.0

## 🎯 Usage

1. Enter any text (tweet, review, comment, etc.) in the input box
2. Click "Analyze Sentiment"
3. View the results:
   - **Sentiment Label**: Positive or Negative
   - **Confidence Score**: Percentage confidence in the prediction
   - **Analyzed Text**: Your input text

## 📁 Project Structure

```
.
├── app.py                 # Main Flask application
├── templates/
│   └── index.html        # Beautiful UI template
├── static/
│   ├── confusion_matrix.png
│   └── training_curves.png
├── sentiment_model.keras  # Trained model (not in repo, see MODEL_FILES.md)
├── tokenizer.joblib       # Text tokenizer (not in repo, see MODEL_FILES.md)
├── requirements.txt       # Python dependencies
├── MODEL_FILES.md        # Instructions for model files
└── README.md             # This file
```

**Note:** The model files (`sentiment_model.keras`, `tokenizer.joblib`) are not included in this repository due to GitHub's file size limits. See `MODEL_FILES.md` for setup instructions.

## 🔧 Troubleshooting

### Port Already in Use
If port 8080 is in use, change it in `app.py`:
```python
port = int(os.environ.get("PORT", 8080))  # Change 8080 to any free port
```

Or set environment variable:
```bash
PORT=5001 python app.py
```

### Missing Model Files
Ensure `sentiment_model.keras` and `tokenizer.joblib` are in the project root.

### Images Not Showing
Make sure `confusion_matrix.png` and `training_curves.png` exist in the `static/` folder.

## 🎓 Model Details

- **Architecture**: Bidirectional LSTM with Attention mechanism
- **Dataset**: Sentiment140 (1.6M tweets)
- **Task**: Binary sentiment classification (Positive/Negative)

## 📝 API Endpoints

- `GET /` - Main web interface
- `POST /predict` - Predict sentiment from form data
- `POST /api/predict` - JSON API endpoint

### API Example
```bash
curl -X POST http://localhost:8080/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product!"}'
```

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Sentiment140 dataset
- TensorFlow/Keras for deep learning framework
- Flask for web framework

---

**Made with ❤️ using TensorFlow & Flask**

