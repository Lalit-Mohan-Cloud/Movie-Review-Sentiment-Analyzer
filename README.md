# 🎬 Movie Review Sentiment Analyzer

This project is a **Streamlit-based web application** that uses a **Multinomial Naive Bayes model** trained on movie reviews to predict whether a given review expresses a **positive** or **negative** sentiment.

It combines **Natural Language Processing (NLP)** techniques such as tokenization, stopword removal, stemming, and TF-IDF vectorization with a lightweight web interface for real-time predictions.

---

## 🚀 Features

* **User-friendly Web App** built with Streamlit
* **Preprocessing pipeline** (tokenization, stopword removal, stemming) consistent with training phase
* **TF-IDF Vectorizer** to convert reviews into feature vectors
* **Multinomial Naive Bayes Model** for fast and accurate sentiment classification
* Real-time **positive/negative prediction** with styled output messages

---

## 🛠️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/movie-review-sentiment-analyzer.git
cd movie-review-sentiment-analyzer
```

### 2. Install Dependencies

Make sure you have Python 3.8+ installed. Install required packages:

```bash
pip install -r requirements.txt
```

### 3. NLTK Resources

The app automatically downloads necessary **NLTK stopwords** and **punkt tokenizer** (cached after first run).

If needed, you can manually download them:

```python
import nltk
nltk.download("stopwords")
nltk.download("punkt")
```

### 4. Model Files

Ensure the following files are present in the project directory:

* `sentiment_model.pkl` → Trained Naive Bayes model
* `tfidf_vectorizer.pkl` → Fitted TF-IDF vectorizer

---

## ▶️ Running the App

Run the Streamlit app locally:

```bash
streamlit run app.py
```

This will start a local server. Open the provided link in your browser to use the sentiment analyzer.

---

## 📂 Project Structure

```
movie-review-sentiment-analyzer/
│── app.py                     # Main Streamlit application
│── sentiment_model.pkl        # Trained Naive Bayes model
│── tfidf_vectorizer.pkl       # Saved TF-IDF vectorizer
│── requirements.txt           # Python dependencies
│── README.md                  # Project documentation
```

---

## 🧠 Model & Preprocessing

* **Preprocessing Steps:**

  * Convert text to lowercase
  * Tokenization with NLTK
  * Remove stopwords and punctuation
  * Apply stemming with Porter Stemmer
* **Model:** Multinomial Naive Bayes trained on vectorized text data
* **Feature Extraction:** TF-IDF Vectorizer

---

## 🖥️ Usage

1. Enter a movie review in the text area.
2. Click **"Analyze Sentiment"**.
3. The app will display whether the review is **Positive ✅** or **Negative ❌**.
4. It also shows the **processed text** that was fed into the model.

---

## 📦 Requirements

* Python 3.8+
* Streamlit
* NLTK
* scikit-learn
* pickle

Install them via:

```bash
pip install streamlit nltk scikit-learn
```

---

## ⚠️ Error Handling

* If model/vectorizer files are missing, the app will display an error message.
* If no text is entered, a warning is shown.
* Preprocessing is strictly consistent with training to avoid mismatched predictions.

---

## 🌟 Future Improvements

* Add **probability confidence scores** for predictions
* Train on a larger dataset for better accuracy
* Deploy on **Streamlit Cloud / Hugging Face Spaces**
* Extend to **multi-class classification** (e.g., Neutral sentiment)

---

## 👨‍💻 Author

Developed by **Lalit Mohan**.
Feel free to contribute or open issues! 🚀

---
