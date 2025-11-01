import os
import re
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer, Dense
import tensorflow as tf


class BetterAttention(Layer):
    def __init__(self, units=64, return_attention=False, **kwargs):
        super(BetterAttention, self).__init__(**kwargs)
        self.return_attention = return_attention
        self.W = Dense(units)
        self.V = Dense(1)

    def call(self, inputs):
        score = self.V(tf.nn.tanh(self.W(inputs)))
        attention_weights = tf.nn.softmax(score, axis=1)
        context_vector = attention_weights * inputs
        context_vector = tf.reduce_sum(context_vector, axis=1)
        if self.return_attention:
            return context_vector, attention_weights
        else:
            return context_vector


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\@\w+|\#", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "sentiment_model.keras")
TOKENIZER_PATH = os.path.join(APP_DIR, "tokenizer.joblib")


def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(
            "Missing 'sentiment_model.keras' or 'tokenizer.joblib'. Place them next to app.py."
        )
    model = load_model(MODEL_PATH, custom_objects={"BetterAttention": BetterAttention})
    tokenizer = joblib.load(TOKENIZER_PATH)
    try:
        max_len = int(model.input_shape[1])
    except Exception:
        max_len = 40
    return model, tokenizer, max_len


model, tokenizer, INFER_MAX_LEN = load_artifacts()

app = Flask(__name__)


def predict_label_and_confidence(text: str):
    if text is None or not str(text).strip():
        return "", 0.0
    cleaned = clean_text(str(text))
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=INFER_MAX_LEN, padding='post', truncating='post')
    prob = float(model.predict(pad, verbose=0)[0][0])
    label = "Positive" if prob >= 0.5 else "Negative"
    confidence = prob if label == "Positive" else 1.0 - prob
    return label, round(confidence, 4)


@app.get("/")
def index():
    return render_template("index.html", prediction=None)


@app.post("/predict")
def predict():
    text = request.form.get("text", "")
    label, confidence = predict_label_and_confidence(text)
    return render_template("index.html", prediction={"label": label, "confidence": confidence, "text": text})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    label, confidence = predict_label_and_confidence(text)
    return jsonify({"label": label, "confidence": confidence})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)


