"""Text encoding helpers shared by training, prediction, and tests."""

from __future__ import annotations

import re

import numpy as np

PAD_INDEX = 0
START_INDEX = 1
UNKNOWN_INDEX = 2
INDEX_OFFSET = 3


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text.lower())
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def encode_text(text: str, word_index: dict[str, int], maxlen: int, vocab_size: int) -> np.ndarray:
    tokens = clean_text(text).split()
    encoded = [START_INDEX]
    for token in tokens:
        index = word_index.get(token, UNKNOWN_INDEX - INDEX_OFFSET) + INDEX_OFFSET
        encoded.append(index if index < vocab_size else UNKNOWN_INDEX)
    encoded = encoded[-maxlen:]
    return np.pad(encoded, (maxlen - len(encoded), 0), constant_values=PAD_INDEX)


def decode_sequence(sequence: np.ndarray, reverse_index: dict[int, str]) -> str:
    words = []
    for index in sequence:
        if index >= INDEX_OFFSET:
            words.append(reverse_index.get(int(index) - INDEX_OFFSET, "<unk>"))
    return " ".join(words)
