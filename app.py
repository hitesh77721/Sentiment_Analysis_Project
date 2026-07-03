import gradio as gr
import pandas as pd
import joblib
import re
import string
import contractions
import emoji
import nltk

# Download required NLTK resources
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ===========================
# Load Model
# ===========================

model = joblib.load("sentiment_pipeline.pkl")

# ===========================
# NLP Objects
# ===========================

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ===========================
# Preprocessing Function
# ===========================

def preprocess(text):

    text = text.lower()

    text = contractions.fix(text)

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"http\S+|www\S+", "", text)

    text = emoji.replace_emoji(text, replace="")

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = re.sub(r"\d+", "", text)

    words = word_tokenize(text)

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# ===========================
# Prediction Function
# ===========================

def predict(review):

    if review.strip() == "":
        return (
            "Please enter a review.",
            {},
            "",
            0
        )

    clean_review = preprocess(review)

    review_length = len(review)

    df = pd.DataFrame({
        "clean_review": [clean_review],
        "review_length": [review_length]
    })

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0]

    sentiment = (
        "😊 Positive Review"
        if prediction == 1
        else "😞 Negative Review"
    )

    confidence = {
        "Positive": float(probability[1]),
        "Negative": float(probability[0])
    }

    return (
        sentiment,
        confidence,
        clean_review,
        review_length
    )

# ===========================
# UI
# ===========================

with gr.Blocks(theme=gr.themes.Soft(), title="Movie Sentiment Analysis") as demo:

    gr.Markdown(
        """
        # 🎬 Movie Review Sentiment Analyzer

        Enter a movie review below and the model will predict whether it is **Positive** or **Negative**.
        """
    )

    review_input = gr.Textbox(
        label="Movie Review",
        lines=8,
        placeholder="Type your movie review here..."
    )

    predict_btn = gr.Button("🔍 Predict", variant="primary")

    gr.Markdown("---")

    prediction_box = gr.Textbox(
        label="Prediction"
    )

    confidence_box = gr.Label(
        label="Confidence"
    )

    gr.Markdown("---")

    clean_review_box = gr.Textbox(
        label="Preprocessed Review",
        lines=4
    )

    review_length_box = gr.Number(
        label="Review Length (Characters)"
    )

    predict_btn.click(
        fn=predict,
        inputs=review_input,
        outputs=[
            prediction_box,
            confidence_box,
            clean_review_box,
            review_length_box
        ]
    )

demo.launch()