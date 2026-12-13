import pickle
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize


st.set_page_config(page_title="Feedback Intelligence", page_icon="FI", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "backend" / "models"


@st.cache_resource
def load_resources():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("vader_lexicon", quiet=True)

    with (MODEL_DIR / "sentiment_model.pkl").open("rb") as model_file:
        sentiment_model = pickle.load(model_file)
    with (MODEL_DIR / "meaning_model.pkl").open("rb") as model_file:
        meaning_model = pickle.load(model_file)

    return (
        sentiment_model,
        meaning_model,
        set(stopwords.words("english")),
        SentimentIntensityAnalyzer(),
    )


def analyze(text, sentiment_model, meaning_model, stop_words, sentiment_analyzer):
    if not text.strip():
        return {"text": text, "sentiment": "Neutral", "meaning": "Unknown", "keywords": []}

    words = word_tokenize(text.lower())
    keywords = sorted({word for word in words if word.isalnum() and word not in stop_words})
    meaning_vectorizer = meaning_model.named_steps["tfidfvectorizer"]
    known_content_words = [
        word
        for word in words
        if word.isalnum()
        and word not in stop_words
        and word in meaning_vectorizer.vocabulary_
    ]
    sentiment = str(sentiment_model.predict([text])[0])
    compound = sentiment_analyzer.polarity_scores(text)["compound"]
    if compound <= -0.4:
        sentiment = "Negative"
    elif compound >= 0.4:
        sentiment = "Positive"

    return {
        "text": text,
        "sentiment": sentiment,
        "meaning": str(meaning_model.predict([text])[0]) if known_content_words else "Unknown",
        "keywords": keywords,
    }


st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #f3f7f5 0%, #edf1f7 58%, #fbf5eb 100%); }
    .block-container { max-width: 1080px; padding-top: 3rem; }
    .eyebrow { color: #527b6b; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.12em; }
    h1 { color: #172923; padding-top: 0.35rem; }
    div[data-testid="stForm"] { background: rgba(255,255,255,0.78); border: 1px solid #dce5df; border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">CUSTOMER FEEDBACK / NLP</div>', unsafe_allow_html=True)
st.title("Feedback Intelligence")
st.caption("Classify sentiment, infer intent, and surface the words that matter.")

try:
    sentiment_model, meaning_model, stop_words, sentiment_analyzer = load_resources()
except Exception as error:
    st.error(f"Could not load the trained models or language resources: {error}")
    st.stop()

single_tab, batch_tab = st.tabs(["Single review", "Batch analysis"])

with single_tab:
    with st.form("single_review"):
        review = st.text_area("Review", placeholder="Paste customer feedback here...", height=150)
        submitted = st.form_submit_button("Analyze feedback", type="primary")

    if submitted:
        result = analyze(review, sentiment_model, meaning_model, stop_words, sentiment_analyzer)
        if not review.strip():
            st.info("Enter feedback text to analyze.")
        else:
            sentiment_col, meaning_col = st.columns(2)
            sentiment_col.metric("Sentiment", result["sentiment"])
            meaning_col.metric("Likely intent", result["meaning"])
            st.markdown("**Keywords**")
            st.write(", ".join(result["keywords"]) if result["keywords"] else "No keywords found.")

with batch_tab:
    with st.form("batch_reviews"):
        reviews = st.text_area(
            "Reviews, one per line",
            placeholder="The delivery was quick and easy.\nThe app keeps crashing.",
            height=190,
        )
        batch_submitted = st.form_submit_button("Analyze batch", type="primary")

    if batch_submitted:
        texts = [line.strip() for line in reviews.splitlines() if line.strip()]
        if not texts:
            st.info("Add at least one review, with each review on its own line.")
        else:
            results = [
                analyze(text, sentiment_model, meaning_model, stop_words, sentiment_analyzer)
                for text in texts
            ]
            st.dataframe(
                [
                    {
                        "Review": result["text"],
                        "Sentiment": result["sentiment"],
                        "Likely intent": result["meaning"],
                        "Keywords": ", ".join(result["keywords"]),
                    }
                    for result in results
                ],
                width="stretch",
                hide_index=True,
            )