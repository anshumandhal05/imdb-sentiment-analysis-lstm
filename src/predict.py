"""Predict sentiment for one review using the trained LSTM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.datasets import imdb

from src.text_utils import encode_text


def predict(text: str, output_dir: str = "outputs") -> dict:
    output = Path(output_dir)
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(output / "imdb_lstm.keras")
    encoded = encode_text(
        text,
        imdb.get_word_index(),
        maxlen=config["maxlen"],
        vocab_size=config["vocab_size"],
    ).reshape(1, -1)
    probability = float(model.predict(encoded, verbose=0).ravel()[0])
    return {
        "sentiment": "positive" if probability >= 0.5 else "negative",
        "positive_probability": probability,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Movie review text")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    print(json.dumps(predict(args.text, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
