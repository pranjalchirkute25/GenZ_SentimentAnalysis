import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
import pickle
import os
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Setup NLTK
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

def train_and_save():
    print("Loading data...")
    # Go up one level to find data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'reviews.csv')
    df = pd.read_csv(data_path)
    
    # Fill NaN values
    df.fillna('', inplace=True)

    print("Training Sentiment Analysis Model...")
    # Sentiment Model: Removing stop_words to keep negations like 'not'
    sentiment_pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 3)),
        LogisticRegression(max_iter=1000)
    )
    sentiment_pipeline.fit(df['text'], df['sentiment'])

    print("Training Meaning Interpretation Model...")
    # Meaning Model
    meaning_pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        KNeighborsClassifier(n_neighbors=1)
    )
    meaning_pipeline.fit(df['text'], df['meaning'])

    # Save models
    os.makedirs(os.path.join(os.path.dirname(__file__), 'models'), exist_ok=True)
    sentiment_path = os.path.join(os.path.dirname(__file__), 'models', 'sentiment_model.pkl')
    meaning_path = os.path.join(os.path.dirname(__file__), 'models', 'meaning_model.pkl')
    
    with open(sentiment_path, 'wb') as f:
        pickle.dump(sentiment_pipeline, f)
        
    with open(meaning_path, 'wb') as f:
        pickle.dump(meaning_pipeline, f)

    print("Models saved successfully in backend/models.")

if __name__ == '__main__':
    train_and_save()
