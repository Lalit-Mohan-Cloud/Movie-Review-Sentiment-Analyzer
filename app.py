import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
import warnings

# Suppress NLTK download warnings
warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. Preprocessing Function (Must match the training function exactly) ---

@st.cache_resource
def load_nltk_resources():
    """Download necessary NLTK data (cached to run only once)."""
    try:
        nltk.data.find('corpora/stopwords')
    except nltk.downloader.DownloadError:
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
        nltk.download('punkt')

load_nltk_resources()

# Initialize Porter Stemmer and stopwords list
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))
punctuation = string.punctuation

def transform_text(text):
    """Applies the exact cleaning steps used during model training."""
    text = text.lower()
    
    # Tokenization using NLTK (as used in the original notebook)
    text_tokens = nltk.word_tokenize(text)

    y = []
    for i in text_tokens:
        # Keep alphanumeric tokens
        if i.isalnum():
            y.append(i)

    # Remove stopwords and punctuation (though punctuation should be largely gone 
    # due to .isalnum(), this matches the original logic structure)
    text = y[:]
    y.clear()
    for i in text:
        if i not in stop_words and i not in punctuation:
            y.append(i)

    # Apply Stemming
    text = y[:]
    y.clear()
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# --- 2. Load Model and Vectorizer ---

@st.cache_resource
def load_model_and_vectorizer():
    """Loads the pickled model and vectorizer from disk."""
    try:
        # Load the fitted TfidfVectorizer
        with open('tfidf_vectorizer.pkl', 'rb') as file:
            vectorizer = pickle.load(file)

        # Load the trained Naive Bayes Model
        with open('sentiment_model.pkl', 'rb') as file:
            model = pickle.load(file)
            
        return vectorizer, model
    except FileNotFoundError:
        st.error("Model files not found! Please ensure 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl' are in the same directory as this script.")
        return None, None
    except Exception as e:
        st.error(f"An error occurred while loading files: {e}")
        return None, None

tfidf_vectorizer, model = load_model_and_vectorizer()

# --- 3. Streamlit UI and Prediction Logic ---

def main():
    st.set_page_config(page_title="Movie Review Sentiment Analyzer", layout="centered")

    st.title("🎬 Movie Review Sentiment Analyzer")
    st.markdown("Use the trained Multinomial Naive Bayes model to predict if a review is positive or negative.")

    if tfidf_vectorizer is None or model is None:
        return # Stop execution if files couldn't be loaded

    # Input Text Area
    user_input = st.text_area(
        "Enter a Movie Review below:",
        height=200,
        placeholder="e.g., The acting was superb, but the plot was a confusing mess of tropes and bad writing."
    )

    # Prediction Button
    if st.button("Analyze Sentiment", use_container_width=True):
        if not user_input.strip():
            st.warning("Please enter a review to analyze.")
        else:
            with st.spinner('Analyzing the review...'):
                # 1. Preprocess the input text
                processed_text = transform_text(user_input)

                # 2. Vectorize the processed text
                # We use .transform() here, not .fit_transform()
                vectorized_review = tfidf_vectorizer.transform([processed_text])

                # 3. Predict the sentiment (returns 0 or 1)
                prediction = model.predict(vectorized_review)[0]

                # 4. Interpret and display result
                st.subheader("Analysis Result:")
                
                if prediction == 1:
                    st.success("✅ Positive Sentiment")
                    st.balloons()
                    st.markdown(
                        "<div style='background-color:#d4edda; color:#155724; padding: 10px; border-radius: 5px; font-weight: bold;'>The model is confident this review is POSITIVE.</div>", 
                        unsafe_allow_html=True
                    )
                else:
                    st.error("❌ Negative Sentiment")
                    st.markdown(
                        "<div style='background-color:#f8d7da; color:#721c24; padding: 10px; border-radius: 5px; font-weight: bold;'>The model suggests this review is NEGATIVE.</div>", 
                        unsafe_allow_html=True
                    )
                    
            st.info(f"**Processed Text (Features Used):** {processed_text}")

if __name__ == "__main__":
    main()
