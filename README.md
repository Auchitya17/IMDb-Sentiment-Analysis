
# IMDb Movie Review Sentiment Analysis

## Project Overview

This project uses Natural Language Processing and Machine Learning
to classify IMDb movie reviews as positive or negative.

## Dataset

IMDb Movie Reviews dataset from Hugging Face.

Training samples: 25,000

Testing samples: 25,000

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- Joblib

## NLP Preprocessing

- Lowercasing
- HTML removal
- URL removal
- Punctuation removal
- Number removal
- Stopword removal
- Stemming

## Machine Learning Models

1. Naive Bayes + CountVectorizer
2. Naive Bayes + TF-IDF
3. Logistic Regression + TF-IDF

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Deployment

The application is deployed using Streamlit.

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
