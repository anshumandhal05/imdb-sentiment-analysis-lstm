from pathlib import Path

import streamlit as st

from src.predict import predict

st.set_page_config(page_title="IMDB Sentiment Analysis", layout="centered")
st.title("IMDB Sentiment Analysis with LSTM")
st.write("Enter a movie review and classify it as positive or negative.")

if not Path("outputs/imdb_lstm.keras").exists():
    st.warning("Train the model first: python -m src.train")
    st.stop()

review = st.text_area("Movie review", height=180)
if st.button("Predict sentiment") and review.strip():
    result = predict(review)
    st.metric("Sentiment", result["sentiment"].title())
    st.metric("Positive probability", f"{result['positive_probability']:.1%}")
