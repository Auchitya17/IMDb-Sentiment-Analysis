
import streamlit as st
import joblib
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# Download NLTK stopwords
nltk.download("stopwords", quiet=True)

# Load stopwords and stemmer
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# Text preprocessing function
def preprocess_text(text):

    text = text.lower()

    # Remove HTML
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove numbers
    text = re.sub(r"\d+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization
    words = text.split()

    # Stopword removal
    words = [
        word for word in words
        if word not in stop_words
    ]

    # Stemming
    words = [
        stemmer.stem(word)
        for word in words
    ]

    return " ".join(words)


# Load trained model
model = joblib.load("model.pkl")


# Streamlit page
st.set_page_config(
    page_title="IMDb Sentiment Analysis",
    page_icon="🎬"
)

st.title("🎬 IMDb Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review and the model will predict whether "
    "the sentiment is positive or negative."
)


review = st.text_area(
    "Enter your movie review:",
    height=150
)


if st.button("Predict Sentiment"):

    if not review.strip():

        st.warning(
            "Please enter a movie review before clicking Predict."
        )

    else:

        cleaned_review = preprocess_text(review)

        prediction = model.predict(
            [cleaned_review]
        )

        if prediction[0] == 1:

            st.success("😊 POSITIVE REVIEW")

        else:

            st.error("😞 NEGATIVE REVIEW")
