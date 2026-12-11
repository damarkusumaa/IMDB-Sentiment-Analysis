# 🎬 IMDB Movie Review Sentiment Analysis

Aplikasi klasifikasi sentimen (**Positive** vs **Negative**) pada ulasan film berbahasa Inggris menggunakan pendekatan **Natural Language Processing (NLP)** dan **Classical Machine Learning**, dilengkapi web app interaktif berbasis **Streamlit**.

🔗 **Live Demo:** *https://imdb-sentiment-app-analysis.streamlit.app/*

---

## 📊 Dataset
- **Sumber:** [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Ukuran:** 50.000 ulasan → **49.582** ulasan unik setelah menghapus 418 data duplikat
- **Distribusi Kelas:** Seimbang (~50% Positive, ~50% Negative)
- **Split Data:** 80% Train / 20% Test (*stratified*)

---

## 🧠 Pipeline NLP & Modeling
1. **Text Preprocessing:**
   - Menghapus tag HTML (`<br />`)
   - Mengubah ke huruf kecil (*lowercase*)
   - Menghapus angka dan tanda baca
   - Menghapus *stopwords* (NLTK) **tanpa membuang kata negasi** (`not`, `no`, `never`, dll.) agar konteks sentimen tetap terjaga
2. **Feature Extraction:**
   - `TfidfVectorizer` dengan *unigram* & *bigram* (`ngram_range=(1, 2)`), `max_features=20000`, dan `sublinear_tf=True`
3. **Model Klasifikasi:**
   - Membandingkan Logistic Regression, Linear SVM, dan Multinomial Naive Bayes

---

## 📈 Hasil Evaluasi (Test Set)

| Model | Accuracy | F1-Score |
| :--- | :---: | :---: |
| **Logistic Regression** *(Selected)* | **90.45%** | **90.56%** |
| Linear SVM (`LinearSVC`) | 90.21% | 90.31% |
| Multinomial Naive Bayes | 87.85% | 88.03% |

**Detail Model Terbaik (Logistic Regression):**
- **Precision:** 0.91 (Negative) / 0.90 (Positive)
- **Recall:** 0.90 (Negative) / 0.91 (Positive)
- **ROC-AUC Score:** **0.9682**

---

## 📁 Struktur Project

```text
imdb-sentiment-app/
├── app.py                   # Aplikasi web Streamlit
├── sentiment_model.joblib   # Pipeline terlatih (TF-IDF + Logistic Regression)
├── requirements.txt         # Dependensi Python
└── README.md                # Dokumentasi project
```

---

## 🚀 Cara Menjalankan Secara Lokal

1. Clone repository:
   ```bash
   git clone https://github.com/<username>/imdb-sentiment-app.git
   cd imdb-sentiment-app
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
