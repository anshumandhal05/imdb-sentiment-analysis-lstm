# IMDB Sentiment Analysis using LSTM

An NLP project that classifies IMDB movie reviews as positive or negative. It compares a TF-IDF + Logistic Regression baseline with an embedding + LSTM deep-learning model, then serves the LSTM through a Streamlit app.

## What this project demonstrates

- Text cleaning and tokenisation
- Vocabulary limits, unknown-word handling, and sequence padding
- TF-IDF features with a Logistic Regression baseline
- Word embeddings and LSTM sequence modelling with TensorFlow/Keras
- Accuracy, F1-score, and classification-report evaluation
- Model saving, prediction code, tests, and a Streamlit interface

## Dataset

The project uses the IMDB dataset provided by `tensorflow.keras.datasets.imdb`. It downloads automatically during training and is not committed to this repository.

## Train the models

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train --epochs 5
```

Outputs are written to `outputs/`:

- `imdb_lstm.keras`
- `metrics.json`
- `config.json`
- `training_accuracy.png`

## Predict one review

```bash
python -m src.predict "The acting was excellent and the story kept me interested."
```

## Run the app

```bash
streamlit run app.py
```

## Results to record after training

| Model | Accuracy | F1-score |
|---|---:|---:|
| TF-IDF + Logistic Regression | _fill after running_ | _fill after running_ |
| Embedding + LSTM | _fill after running_ | _fill after running_ |

## Interview points

- Why a strong TF-IDF baseline is necessary before claiming deep learning is better
- How embeddings represent words as dense vectors
- Why sequences are padded or truncated
- How dropout reduces overfitting
- Why sarcasm, negation, and domain shift remain difficult

## Limitations and next steps

- The model is trained on English movie reviews and may not generalise to other domains.
- A transformer model would likely perform better but requires more compute.
- Error analysis should inspect false positives and false negatives, especially reviews with mixed sentiment.

## Reference

Project idea referenced from Siddhardhan's Machine Learning Projects playlist, item 44: Sentiment Analysis on IMDB Reviews with LSTM. This repository contains an independently structured implementation with a TF-IDF baseline, prediction module, tests, and a Streamlit app.
