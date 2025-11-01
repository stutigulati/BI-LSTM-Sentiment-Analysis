import os
import re
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\@\w+|\#", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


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


def build_model(vocab_size: int, embedding_dim: int, max_len: int) -> Model:
    inputs = Input(shape=(max_len,))
    x = Embedding(input_dim=vocab_size, output_dim=embedding_dim)(inputs)
    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Dropout(0.45)(x)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(0.45)(x)
    x = BetterAttention(units=64, return_attention=False)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(32, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=3e-3), metrics=['accuracy'])
    return model


def load_sentiment140(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding='ISO-8859-1', header=None)
    # Sentiment140 format columns:
    # 0: target (0=neg, 4=pos), 1: ids, 2: date, 3: flag, 4: user, 5: text
    df = df[[0, 5]].copy()
    df.columns = ['sentiment', 'text']
    df['sentiment'] = df['sentiment'].map({0: 0, 4: 1})
    return df


def main():
    parser = argparse.ArgumentParser(description="Train BiLSTM+Attention sentiment model locally")
    parser.add_argument("--data", required=True, help="Path to Sentiment140 CSV (training.1600000.processed.noemoticon.csv)")
    parser.add_argument("--vocab_size", type=int, default=50000, help="Max vocabulary size")
    parser.add_argument("--max_len", type=int, default=40, help="Sequence length to pad/truncate to")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--out_dir", default=".", help="Output directory for model/tokenizer")
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N rows (0 = all)")
    parser.add_argument("--shuffle_before_limit", action="store_true", help="Shuffle dataset before taking --limit")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading data...")
    df = load_sentiment140(args.data)
    print(f"Rows: {len(df)}")

    if args.limit and args.limit > 0:
        if args.shuffle_before_limit:
            df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        df = df.iloc[: args.limit].copy()
        print(f"Subsetting to first {len(df)} rows")

    print("Cleaning text...")
    df['clean_text'] = df['text'].astype(str).apply(clean_text)

    print("Tokenizing...")
    tokenizer = Tokenizer(num_words=args.vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['clean_text'])
    sequences = tokenizer.texts_to_sequences(df['clean_text'])

    print("Padding...")
    X = pad_sequences(sequences, maxlen=args.max_len, padding='post', truncating='post')
    y = df['sentiment'].astype(int).values

    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Train distribution:", Counter(y_train))
    print("Test distribution:", Counter(y_test))

    print("Building model...")
    model = build_model(vocab_size=args.vocab_size, embedding_dim=256, max_len=args.max_len)
    model.summary()

    early_stop = EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=1, min_lr=1e-6)

    print("Training...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=1,
    )

    model_path = os.path.join(args.out_dir, "sentiment_model.keras")
    tok_path = os.path.join(args.out_dir, "tokenizer.joblib")
    print(f"Saving model to {model_path}")
    model.save(model_path)
    print(f"Saving tokenizer to {tok_path}")
    joblib.dump(tokenizer, tok_path)

    # --- Metrics & Visualizations ---
    print("Generating evaluation metrics and plots...")
    # 1) Training curves
    fig = plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history.get('loss', []), label='Train Loss')
    plt.plot(history.history.get('val_loss', []), label='Val Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history.get('accuracy', []), label='Train Acc')
    plt.plot(history.history.get('val_accuracy', []), label='Val Acc')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    curves_path = os.path.join(args.out_dir, "training_curves.png")
    plt.savefig(curves_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {curves_path}")

    # 2) Classification report & confusion matrix
    y_pred_probs = model.predict(X_test, batch_size=512, verbose=1)
    y_pred = (y_pred_probs >= 0.5).astype(int).flatten()

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    fig2 = plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    cm_path = os.path.join(args.out_dir, "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close(fig2)
    print(f"Saved confusion matrix to {cm_path}")

    print("Done.")


if __name__ == "__main__":
    main()


