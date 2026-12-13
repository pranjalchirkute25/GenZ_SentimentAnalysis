import pickle
import os
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Setup NLTK
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

backend_dir = os.path.join(os.path.dirname(__file__), 'backend')
sentiment_path = os.path.join(backend_dir, 'models', 'sentiment_model.pkl')
meaning_path = os.path.join(backend_dir, 'models', 'meaning_model.pkl')

with open(sentiment_path, 'rb') as f:
    sentiment_model = pickle.load(f)
with open(meaning_path, 'rb') as f:
    meaning_model = pickle.load(f)

def extract_keywords(text: str):
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(str(text).lower())
    keywords = [word for word in words if word.isalnum() and word not in stop_words]
    return list(set(keywords))

test_sentences = [
    "I absolutely love this new feature, it works perfectly!",
    "The system is so slow and keeps crashing, terrible experience.",
    "The UI is okay, but it lacks some of the advanced features I need.",
    "Can you help me reset my password?",
    "Could be better."
]

print("Testing model on new data...\n")
for text in test_sentences:
    sentiment = sentiment_model.predict([text])[0]
    meaning = meaning_model.predict([text])[0]
    keywords = extract_keywords(text)
    print(f"Text: '{text}'")
    print(f"Sentiment: {sentiment}")
    print(f"Meaning: {meaning}")
    print(f"Keywords: {keywords}")
    print("-" * 50)
