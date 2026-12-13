import logging
import coloredlogs
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Configure Logging
coloredlogs.install(level='INFO', fmt='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global model variables
sentiment_model = None
meaning_model = None

def load_models():
    """Load pre-trained models and required NLTK data."""
    global sentiment_model, meaning_model
    try:
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        sentiment_path = os.path.join(backend_dir, 'models', 'sentiment_model.pkl')
        meaning_path = os.path.join(backend_dir, 'models', 'meaning_model.pkl')
        
        logger.info("Initializing NLTK data...")
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)

        if os.path.exists(sentiment_path) and os.path.exists(meaning_path):
            with open(sentiment_path, 'rb') as f:
                sentiment_model = pickle.load(f)
            with open(meaning_path, 'rb') as f:
                meaning_model = pickle.load(f)
            logger.info("Models loaded successfully from artifacts.")
        else:
            logger.warning("Models not found at expected paths. Check 'models/' directory.")
            
    except Exception as e:
        logger.error(f"Failed to initialize backend models: {str(e)}")

def extract_keywords(text: str):
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(str(text).lower())
    
    # Filter non-alphanumeric and stopwords
    keywords = [word for word in words if word.isalnum() and word not in stop_words]
    
    # Return unique keywords
    return list(set(keywords))

@app.route("/analyze", methods=["POST"])
def analyze_text():
    if not sentiment_model or not meaning_model:
        return jsonify({"error": "Models are not loaded."}), 500
        
    data = request.json
    text = data.get("text", "")
    
    if not text.strip():
        return jsonify({
            "text": text,
            "sentiment": "Neutral",
            "meaning": "Unknown",
            "keywords": []
        })
    
    # Predict Sentiment
    sentiment = sentiment_model.predict([text])[0]
    
    # Predict Meaning
    meaning = meaning_model.predict([text])[0]
    
    # Extract Keywords
    keywords = extract_keywords(text)
    
    return jsonify({
        "text": text,
        "sentiment": sentiment,
        "meaning": meaning,
        "keywords": keywords
    })

@app.route("/analyze/bulk", methods=["POST"])
def analyze_bulk():
    if not sentiment_model or not meaning_model:
        return jsonify({"error": "Models are not loaded."}), 500

    data = request.json
    texts = data.get("texts", [])
    
    results = []
    for text in texts:
        if not text.strip():
            results.append({
                "text": text,
                "sentiment": "Neutral",
                "meaning": "Unknown",
                "keywords": []
            })
            continue
            
        sentiment = sentiment_model.predict([text])[0]
        meaning = meaning_model.predict([text])[0]
        keywords = extract_keywords(text)
        
        results.append({
            "text": text,
            "sentiment": sentiment,
            "meaning": meaning,
            "keywords": keywords
        })
    
    return jsonify(results)

@app.route("/status", methods=["GET"])
def status():
    """Health check endpoint to verify backend and model status."""
    return jsonify({
        "status": "online",
        "models_loaded": sentiment_model is not None and meaning_model is not None,
        "environment": "development" if app.debug else "production"
    })

# Load models immediately on startup
load_models()

if __name__ == "__main__":
    # Run the Flask app on port 5000 (default)
    app.run(host="0.0.0.0", port=5000, debug=True)
