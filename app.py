import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords

#Konfigurasi halaman
st.set_page_config(page_title="Sentiment Analysis", page_icon="🎬")
st.title("Sentiment Analysis Movie Reviews")
st.write("Model: TF-IDF + Logistic Regression")

#Cache resource
@st.cache_resource
def load_model():
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english')) - {
        "no", "not", "nor", "never", "don", "don't", "didn", "didn't",
        "doesn", "doesn't", "wasn", "wasn't", "weren", "weren't",
        "won", "won't", "wouldn", "wouldn't", "couldn", "couldn't", "shouldn", "shouldn't"
    }
    model = joblib.load("sentiment_model.joblib")
    return model, stop_words

model, stop_words = load_model()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = [w for w in text.split() if w not in stop_words and len(w) > 1]
    return " ".join(tokens)

#Input pengguna
review = st.text_area("Enter your movie review:", height=140)

if st.button("Analyze", type="primary"):
    if not review.strip():
        st.warning("Tulis teks review-nya dulu ya!")
    else:
        cleaned = clean_text(review)
        prob_pos = model.predict_proba([cleaned])[0][1]
        if prob_pos >= 0.5:
            st.success(f"🟢 **POSITIVE** (Confidence: {prob_pos * 100:.2f}%)")
        else:
            st.error(f"🔴 **NEGATIVE** (Confidence: {(1 - prob_pos) * 100:.2f}%)")