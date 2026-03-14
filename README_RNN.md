# 💬 SentiRNN | Movie Review Sentiment Analysis using RNN

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch)
![NLP](https://img.shields.io/badge/NLP-Text%20Classification-purple?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-85.15%25-brightgreen?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

---

## 📌 Problem Statement

Understanding customer sentiment from text is one of the most valuable applications of Natural Language Processing (NLP). Manually reading thousands of movie reviews to determine sentiment is inefficient and unscalable.

This project builds a **Recurrent Neural Network (RNN) from scratch** using PyTorch to automatically classify IMDB movie reviews as **Positive** or **Negative** — achieving **85.15% test accuracy**.

---

## 📂 Dataset

| Property | Details |
|---|---|
| Dataset | IMDB Movie Reviews |
| Total Records | 50,000 reviews |
| After Deduplication | 49,582 reviews |
| Train Split | 39,665 samples (80%) |
| Test Split | 9,917 samples (20%) |
| Classes | 2 (Positive = 1, Negative = 0) |
| Features | TF-IDF Vectorized (top 5000 features) |

---

## 🔄 Text Preprocessing Pipeline

The raw review text was cleaned through a **6-step NLP pipeline** before model training:

```
Raw Text
   ↓
1. Lowercasing          → "I LOVED it!" → "i loved it!"
   ↓
2. Remove URLs          → strips http/https links
   ↓
3. Remove Punctuations  → keeps only alphanumeric + spaces
   ↓
4. Remove HTML Tags     → strips <br />, <b>, etc.
   ↓
5. Remove Stopwords     → removes "the", "is", "a" etc. (NLTK)
   ↓
6. Stemming             → "running" → "run" (PorterStemmer)
   ↓
TF-IDF Vectorization    → top 5000 features → numerical matrix
```

---

## 🏗️ RNN Model Architecture

```
Input (TF-IDF vector: 5000 features)
        ↓
Unsqueeze → shape: (batch, 1, 5000)
        ↓
RNN Layer (hidden_size=128, num_layers=1)
        ↓
Last Hidden State → FC Linear(128 → 1)
        ↓
Sigmoid Activation → Binary Output (0 or 1)
```

- **RNN Layer** — hidden size of 128 with `batch_first=True`
- **Fully Connected Layer** — maps hidden state to single output
- **Sigmoid Activation** — converts output to probability (threshold: 0.5)
- **Loss Function** — BCELoss (Binary Cross Entropy)
- **Optimizer** — Adam

---

## 🚀 How I Solved It

1. **Data Cleaning** — Built a full NLP preprocessing pipeline using regex and NLTK to clean 50K reviews
2. **Feature Engineering** — Applied TF-IDF Vectorization with `max_features=5000` to convert text into numerical format
3. **Label Encoding** — Encoded `positive → 1` and `negative → 0` using `LabelEncoder`
4. **Dataset & DataLoaders** — Converted sparse matrix to dense tensors and wrapped in PyTorch `TensorDataset` and `DataLoader` (batch_size=64)
5. **Model Design** — Built a custom RNN class inheriting `nn.Module` with RNN + FC layer
6. **Training** — Ran 10 epochs with forward pass → sigmoid → BCELoss → backpropagation → Adam step
7. **Evaluation** — Evaluated in `torch.no_grad()` mode achieving **85.15% accuracy**

---

## 📊 Training Results

| Epoch | Loss |
|---|---|
| 1 | 0.1495 |
| 2 | 0.1560 |
| 3 | 0.2644 |
| 4 | 0.2695 |
| 5 | 0.3557 |
| 6 | 0.1366 |
| 7 | 0.1334 |
| 8 | 0.1302 |
| 9 | 0.3302 |
| 10 | 0.3184 |

> ✅ **Final Test Accuracy: 85.15%**

---

## ⚠️ Challenges Faced

- **Stopword Removal Bug** — Character-level removal caused unintended partial word deletion (e.g., "in" removed from "film" → "flm"). A token-level fix would improve this
- **Sparse to Dense Conversion** — TF-IDF produces sparse matrices; converting to dense arrays with `.toarray()` required careful memory management for 50K samples
- **RNN Vanishing Gradient** — Standard RNNs struggle with long sequences; upgrading to LSTM/GRU would improve performance on longer reviews
- **Loss Fluctuation** — Training loss oscillated across epochs due to the batch-level loss logging; epoch-averaged loss would give a cleaner picture
- **Computational Time** — Training on CPU with 50K samples and 5000 features was slow; GPU acceleration would significantly speed this up

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| PyTorch | Deep learning & RNN architecture |
| Pandas | Data loading & manipulation |
| NLTK | Tokenization, stopword removal, stemming |
| Scikit-learn | TF-IDF Vectorization, Label Encoding, Train-Test Split |
| Regex (re) | URL, HTML & punctuation removal |
| Jupyter Notebook | Development environment |

---

## 📁 Project Structure

```
SentiRNN-Sentiment-Analysis/
│
├── RNN_for_sentimentanalysis.ipynb   # Main notebook
├── IMDB Dataset.csv                  # Dataset (download separately)
└── README.md                         # Project documentation
```

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/abbas2407/SentiRNN-Sentiment-Analysis.git
cd SentiRNN-Sentiment-Analysis

# 2. Install dependencies
pip install torch pandas scikit-learn nltk jupyter

# 3. Download NLTK data (run once)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# 4. Download IMDB Dataset
# Get it from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
# Place as: IMDB Dataset.csv in the project folder

# 5. Launch notebook
jupyter notebook RNN_for_sentimentanalysis.ipynb
```

---

## 🔮 Future Improvements

- Replace RNN with **LSTM or GRU** to handle vanishing gradient and longer sequences
- Use **Word Embeddings** (Word2Vec / GloVe) instead of TF-IDF for richer text representation
- Add **Dropout regularization** to reduce overfitting
- Fix stopword removal to work at **token level** to avoid partial word deletion
- Train on **GPU (CUDA)** for faster experimentation
- Target **90%+** accuracy with LSTM + embeddings

---

## 👤 Author

**Abbas Ali Palsaniya**
📧 abbas.off24@gmail.com
💼 [LinkedIn](https://www.linkedin.com/in/abbasalip)
💻 [GitHub](https://github.com/abbas2407)

---

*⭐ If you found this project helpful, consider giving it a star!*
