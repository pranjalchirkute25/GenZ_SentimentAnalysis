import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# 🔽 Download required NLTK data (only first time)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# 📊 Load dataset
df = pd.read_csv('data/reviews.csv')

# 🧹 Clean dataset
df = df.dropna()
df = df.drop_duplicates()

# 🔧 Preprocessing setup
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    words = word_tokenize(text)
    
    words = [word for word in words if word.isalnum()]
    words = [word for word in words if word not in stop_words]
    
    return " ".join(words)

# ✨ Apply preprocessing
df['cleaned'] = df['text'].apply(clean_text)

# 😊 Sentiment function
def get_sentiment(text):
    analysis = TextBlob(text)
    
    if analysis.sentiment.polarity > 0:
        return "Positive"
    elif analysis.sentiment.polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# 🔍 Apply sentiment analysis
df['sentiment'] = df['cleaned'].apply(get_sentiment)

# 📈 Accuracy (only if label exists)
try:
    from sklearn.metrics import accuracy_score
    if 'label' in df.columns:
        accuracy = accuracy_score(df['label'], df['sentiment'])
        print("\nAccuracy:", accuracy)
except:
    print("\nAccuracy skipped (no labels or sklearn not installed)")

# 📝 Better Summary
def better_summary(texts):
    words = " ".join(texts).split()
    common_words = Counter(words).most_common(10)
    return "Top words: " + ", ".join([word for word, _ in common_words])

summary = better_summary(df['cleaned'])
print("\nSUMMARY:\n", summary)

# 💾 Save output
df[['text', 'cleaned', 'sentiment']].to_csv('outputs/results.csv', index=False)

# 📊 Show sample output
print("\nSample Output:\n")
print(df[['text', 'sentiment']].head())

# 📊 Graph
sns.countplot(x='sentiment', data=df)
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()