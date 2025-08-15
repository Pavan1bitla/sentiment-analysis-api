# train_model.py - Run this file FIRST to create the model files.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import nltk

# --- Download NLTK data (only needs to be done once) ---
# This section ensures all necessary NLTK packages are downloaded before use.
try:
    nltk.data.find('tokenizers/punkt')
except LookupError: # FIX: Changed to LookupError to match modern NLTK versions
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError: # FIX: Changed to LookupError
    nltk.download('stopwords')
# FIX: Added the specific 'punkt_tab' resource to prevent LookupError
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError: # FIX: Changed to LookupError
    nltk.download('punkt_tab')


print("Starting model training process...")

# --- 1. Load and Prepare the Dataset ---
# We'll create a simple dummy dataset for this example.
# In a real project, you would load this from a CSV file (e.g., from Kaggle).
data = {
    'text': [
        "this movie was absolutely fantastic",
        "I loved the acting, what a great plot",
        "the food was delicious and the service was excellent",
        "a truly wonderful experience, highly recommended",
        "amazing product, it works perfectly",
        "this was a complete waste of time",
        "I hated the movie, it was so boring",
        "the service was terrible and the food was cold",
        "a horrible experience, I will not be back",
        "the product broke after one use, very disappointing"
    ],
    'sentiment': [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]  # 1 for Positive, 0 for Negative
}
df = pd.DataFrame(data)
print("Dataset created.")

# --- 2. Text Preprocessing ---
def preprocess_text(text):
    """Cleans and prepares the text for the model."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    stemmer = PorterStemmer()
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]
    return " ".join(stemmed_tokens)

print("Applying text preprocessing...")
df['processed_text'] = df['text'].apply(preprocess_text)

# --- 3. Feature Extraction (Vectorization) ---
# Convert text data into numerical data using TF-IDF
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(df['processed_text'])
y = df['sentiment']
print("Text vectorized.")

# --- 4. Split Data and Train the Model ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)
print("Model trained.")

# --- 5. Evaluate the Model ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# --- 6. Save the Model and Vectorizer ---
# This is the most important step for our API.
joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

print("\n===================================================")
print("✅ Training complete!")
print("✅ 'model.pkl' and 'vectorizer.pkl' have been saved to your project folder.")
print("You can now run the 'app.py' file to start the API server.")
print("===================================================")
