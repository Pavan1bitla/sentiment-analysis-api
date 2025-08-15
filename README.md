# Customer Sentiment Analysis API

This project is a web-based API that analyzes the sentiment (Positive or Negative) of a given text. It is built with a Python Flask backend and a simple HTML/JavaScript frontend.

## Features

-   **REST API Endpoint:** Provides a `/predict` endpoint to get sentiment predictions.
-   **Machine Learning Model:** Uses a Logistic Regression model trained on a sample dataset.
-   **Text Preprocessing:** Cleans and prepares input text using NLTK before analysis.
-   **Interactive Frontend:** A simple web page to interact with the API in real-time.

## Technologies Used

-   **Backend:** Python, Flask
-   **Machine Learning:** Scikit-learn, Pandas, NLTK, Joblib
-   **Frontend:** HTML, CSS (Tailwind), JavaScript

## How to Run This Project

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YourUsername/sentiment-analysis-api.git](https://github.com/YourUsername/sentiment-analysis-api.git)
    cd sentiment-analysis-api
    ```

2.  **Install the required libraries:**
    ```bash
    pip install flask pandas scikit-learn nltk joblib
    ```

3.  **(Optional) Train the model:** The pre-trained model files (`model.pkl`, `vectorizer.pkl`) are included. To retrain the model, run:
    ```bash
    python train_model.py
    ```

4.  **Run the API server:**
    ```bash
    python app.py
    ```

5.  Open your browser and navigate to `http://127.0.0.1:5000` to use the application.