import streamlit as st
from tensorflow.keras.models import load_model
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

st.title("Twitter Sentiment Analysis")

model=load_model('sent_rnn.h5')
with open('tokenizer.pkl', 'rb') as handle:
    tokenizer = pickle.load(handle)

tweet = st.text_area("Enter Tweet:")

if st.button("Predict Sentiment") and tweet.strip():
    # Preprocess the tweet
    tweet_seq = tokenizer.texts_to_sequences([tweet])
    tweet_pad = pad_sequences(tweet_seq,padding='post', maxlen=166)
    
    # Make prediction
    prediction = model.predict(tweet_pad)
    sentiment = np.argmax(prediction, axis=1)[0]
    
    sentiment_dict = {0: "Negative", 1: "Neutral", 2: "Positive"}
    st.write(f"Predicted Sentiment: {sentiment_dict[sentiment]}")