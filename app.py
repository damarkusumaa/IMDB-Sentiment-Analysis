import re
import joblib
import nltk
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from nltk.corpus import stopwords

st.set_page_config(
    page_title="CineSense — Movie Sentiment AI",
    page_icon="🎬",
    layout="wide",
)

# --- Custom CSS untuk tampilan modern ---
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 60%, #14532d 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        color: #f8fafc;
    }
    .hero-sub {
        color: #94a3b8;
        margin-top: 0.4rem;
        font-size: 1rem;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.1);
        background: rgba(30, 41, 59, 0.55);
        margin-bottom: 1rem;
    }
    .pill {
        display: inline-block;
        padding: 4px 12px;
        margin: 4px 4px 4px 0;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .pill-pos { background: rgba(34,197,94,0.18); color: #4ade80; border: 1px solid #22c55e55; }
    .pill-neg { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid #ef444455; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Load model & stopwords ---
@st.cache_resource
def load_assets():
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english")) - {
        "no", "not", "nor", "never", "don", "don't", "didn", "didn't",
        "doesn", "doesn't", "wasn", "wasn't", "weren", "weren't",
        "won", "won't", "wouldn", "wouldn't", "couldn", "couldn't", "shouldn", "shouldn't"
    }
    pipeline = joblib.load("sentiment_model.joblib")
    return pipeline, stop_words

pipeline, stop_words = load_assets()

def clean_text(text: str) -> str:
    text = re.sub(r"<.*?>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if w not in stop_words and len(w) > 1]
    return " ".join(tokens)

def get_top_words(cleaned: str, top_k: int = 8):
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["model"]
    vec = tfidf.transform([cleaned])
    names = tfidf.get_feature_names_out()
    coefs = clf.coef_[0]
    coo = vec.tocoo()
    items = [(names[i], float(val * coefs[i])) for i, val in zip(coo.col, coo.data)]
    items.sort(key=lambda x: abs(x[1]), reverse=True)
    return items[:top_k]

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🎬 CineSense — NLP Sentiment Analyzer</p>
        <p class="hero-sub">
            Analisis sentimen review film berbahasa Inggris berbasis TF-IDF + Logistic Regression
            (Accuracy 90.45% · ROC-AUC 0.9682 pada IMDB 50K).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Layout 2 Kolom ---
col_left, col_right = st.columns([1.2, 1], gap="large")

EXAMPLES = {
    "🌟 Review Positif": "An absolute masterpiece! The cinematography was breathtaking and the acting felt deeply heartfelt.",
    "👎 Review Negatif": "Complete waste of time. The plot made no sense and I was bored out of my mind.",
    "🤔 Negasi / Nuansa": "I expected it to be awful, but it was not bad at all — surprisingly enjoyable!",
}

with col_left:
    st.subheader("✍️ Masukkan Review")
    if "review_text" not in st.session_state:
        st.session_state["review_text"] = EXAMPLES["🌟 Review Positif"]

    b1, b2, b3 = st.columns(3)
    for btn_col, (label, sample) in zip([b1, b2, b3], EXAMPLES.items()):
        if btn_col.button(label, use_container_width=True):
            st.session_state["review_text"] = sample

    review = st.text_area(
        "Teks ulasan (Bahasa Inggris):",
        key="review_text",
        height=160,
        label_visibility="collapsed",
    )
    analyze = st.button("🔍 Analisis Sentimen", type="primary", use_container_width=True)

with col_right:
    st.subheader("📊 Hasil Analisis")
    if analyze or review.strip():
        cleaned = clean_text(review)
        if not cleaned:
            st.warning("Teks terlalu pendek atau tidak mengandung kata yang bisa dianalisis.")
        else:
            probs = pipeline.predict_proba([cleaned])[0]
            prob_neg, prob_pos = float(probs[0]), float(probs[1])
            is_pos = prob_pos >= 0.5
            conf = prob_pos if is_pos else prob_neg
            color = "#22c55e" if is_pos else "#ef4444"
            label_text = "POSITIVE" if is_pos else "NEGATIVE"

            # Kartu hasil
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 5px solid {color};">
                    <div style="font-size:0.85rem; color:#94a3b8;">PREDIKSI SENTIMEN</div>
                    <div style="font-size:1.9rem; font-weight:800; color:{color};">{label_text}</div>
                    <div style="font-size:0.95rem; color:#cbd5e1; margin-top:4px;">
                        Confidence: <b>{conf*100:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Bar probabilitas Plotly
            fig = go.Figure(
                go.Bar(
                    x=[prob_pos * 100, prob_neg * 100],
                    y=["Positive", "Negative"],
                    orientation="h",
                    marker_color=["#22c55e", "#ef4444"],
                    text=[f"{prob_pos*100:.1f}%", f"{prob_neg*100:.1f}%"],
                    textposition="auto",
                )
            )
            fig.update_layout(
                height=150,
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(range=[0, 100], showgrid=False, visible=False),
                font=dict(color="#e2e8f0"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Pill kata paling berpengaruh
            top_words = get_top_words(cleaned)
            if top_words:
                st.caption("Kata / frasa yang paling memengaruhi prediksi:")
                pills_html = "".join(
                    f'<span class="pill {"pill-pos" if score >= 0 else "pill-neg"}">'
                    f'{"+" if score >= 0 else ""}{word}</span>'
                    for word, score in top_words
                )
                st.markdown(pills_html, unsafe_allow_html=True)