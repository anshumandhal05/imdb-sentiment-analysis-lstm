"""Train an IMDB sentiment LSTM and compare it with a TF-IDF baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.text_utils import decode_sequence


def build_lstm(vocab_size: int, maxlen: int) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=(maxlen,)),
            layers.Embedding(vocab_size, 128, mask_zero=True),
            layers.SpatialDropout1D(0.2),
            layers.LSTM(128, dropout=0.2, recurrent_dropout=0.2),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_baseline(x_train, y_train, x_test, y_test, reverse_index, sample_size: int):
    train_texts = [decode_sequence(sequence, reverse_index) for sequence in x_train[:sample_size]]
    test_texts = [decode_sequence(sequence, reverse_index) for sequence in x_test]
    vectorizer = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), sublinear_tf=True)
    train_matrix = vectorizer.fit_transform(train_texts)
    test_matrix = vectorizer.transform(test_texts)
    classifier = LogisticRegression(max_iter=1_000)
    classifier.fit(train_matrix, y_train[:sample_size])
    predictions = classifier.predict(test_matrix)
    return {
        "training_reviews_used": int(sample_size),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1": float(f1_score(y_test, predictions)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--maxlen", type=int, default=300)
    parser.add_argument("--baseline-sample", type=int, default=10_000)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=args.vocab_size)
    word_index = imdb.get_word_index()
    reverse_index = {index: word for word, index in word_index.items()}

    baseline = train_baseline(
        x_train, y_train, x_test, y_test, reverse_index, args.baseline_sample
    )

    x_train_padded = pad_sequences(x_train, maxlen=args.maxlen)
    x_test_padded = pad_sequences(x_test, maxlen=args.maxlen)
    model = build_lstm(args.vocab_size, args.maxlen)
    history = model.fit(
        x_train_padded,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.15,
    )
    probabilities = model.predict(x_test_padded).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "tfidf_logistic_regression_baseline": baseline,
        "lstm": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "f1": float(f1_score(y_test, predictions)),
            "classification_report": classification_report(
                y_test, predictions, target_names=["negative", "positive"], output_dict=True
            ),
        },
        "config": vars(args),
    }

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "imdb_lstm.keras")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps({"vocab_size": args.vocab_size, "maxlen": args.maxlen}, indent=2),
        encoding="utf-8",
    )

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "training_accuracy.png", dpi=160)
    plt.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
