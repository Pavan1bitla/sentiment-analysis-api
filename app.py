# app.py - Main Python file for the Flask API

from flask import Flask, request, jsonify, render_template
import joblib # To load the pre-trained model and vectorizer
import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import nltk

# --- Download NLTK data (only needs to be done once) ---
# This is a necessary step for the text preprocessing functions.
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')


# --- Initialize the Flask App ---
app = Flask(__name__)

# --- Load the Pre-trained Model and Vectorizer ---
# In a real project, these files would be created by a separate training script.
# For this example, we assume 'model.pkl' and 'vectorizer.pkl' exist.
try:
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
except FileNotFoundError:
    print("===================================================")
    print("ERROR: model.pkl or vectorizer.pkl not found.")
    print("Please run the 'train_model.py' script first to generate these files.")
    print("===================================================")
    model = None
    vectorizer = None

# --- Text Preprocessing Function ---
# This function MUST be identical to the one used during model training.
def preprocess_text(text):
    """Cleans and prepares the text for the model."""
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    # Stemming
    stemmer = PorterStemmer()
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]
    return " ".join(stemmed_tokens)

# --- API Endpoints ---

# 1. Route for the main HTML page
@app.route('/')
def home():
    """Renders the HTML frontend."""
    return render_template('index.html')

# 2. Route for the sentiment prediction
@app.route('/predict', methods=['POST'])
def predict():
    """Receives text from the frontend and returns a sentiment prediction."""
    if not model or not vectorizer:
        return jsonify({'error': 'Model not loaded. Please run the training script.'}), 500

    try:
        # Get the text from the POST request's JSON body
        data = request.get_json()
        text_input = data['text']

        if not text_input.strip():
            return jsonify({'error': 'Text input cannot be empty.'}), 400

        # Preprocess the text
        processed_text = preprocess_text(text_input)

        # Vectorize the text
        vectorized_text = vectorizer.transform([processed_text])

        # Make a prediction
        prediction = model.predict(vectorized_text)
        prediction_proba = model.predict_proba(vectorized_text)

        # Interpret the prediction
        sentiment = 'Positive' if prediction[0] == 1 else 'Negative'
        confidence = max(prediction_proba[0]) * 100

        # Return the result as JSON
        return jsonify({
            'sentiment': sentiment,
            'confidence': f'{confidence:.2f}%'
        })

    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({'error': 'An error occurred during prediction.'}), 500

# --- Run the App ---
if __name__ == '__main__':
    # The host='0.0.0.0' makes the app accessible from your local network
    app.run(host='0.0.0.0', port=5000, debug=True)
