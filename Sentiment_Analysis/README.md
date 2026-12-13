# ✨ AI Sentiment Analysis Dashboard

A professional, NLP-powered dashboard for analyzing user feedback sentiment and meaning. Includes a Streamlit dashboard, Flask API, and static frontend.

## 🚀 Key Features
- **Real-time Sentiment Analysis**: Instantly classify feedback as Positive, Negative, or Neutral.
- **Meaning Interpretation**: Understand the underlying intent of the feedback (e.g., Support Request, Bug Report, Praise).
- **Keyword Extraction**: Automatically identify key topics in the text.
- **Batch Processing**: Analyze large sets of feedback lines in a single run.
- **API Status Pulse**: Live monitoring of the backend connectivity status.
- **Modern UI**: Smooth animations, glassmorphism, and responsive design.

## 🛠️ Technology Stack
- **Backend**: Python, Flask, Scikit-Learn, NLTK, Pandas.
- **Frontend**: Vanilla Javascript, CSS3 (Modern Gradients & Glassmorphism), HTML5.
- **Models**: Logistic Regression (Sentiment) and KNN (Meaning) trained on review datasets.

## 📦 Setup & Installation

### Streamlit Dashboard
Run the Streamlit app from this directory:
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
For Streamlit Community Cloud, select `Sentiment_Analysis/streamlit_app.py` as the app file from the workspace repository root. Keep the trained model files in `Sentiment_Analysis/backend/models/` in the repository.

### 1. Backend Setup
```bash
# Navigate to backend directory
cd backend

# Install dependencies
pip install -r requirements.txt

# Run the Flask server
python app.py
```
The server will start at `http://localhost:5000`.

### 2. Frontend Setup
Simply open `frontend/index.html` in your favorite modern browser (Chrome, Edge, Firefox).

## 🧪 Testing
You can test the API endpoints directly using `curl`:
```bash
curl -X POST http://localhost:5000/analyze \
     -H "Content-Type: application/json" \
     -d '{"text": "The app is fast and reliable!"}'
```

## 📂 Project Structure
- `backend/`: Flask application, models, and training scripts.
- `frontend/`: Dashboard UI (HTML, CSS, JS).
- `data/`: Dataset used for model training.
- `src/`: Additional source code and demos.
