# 🔍 Why Do Transformer Models Get Sentiment Wrong?
### Error analysis of BERT, RoBERTa and DistilBERT on Amazon product reviews

**Author:** Himabindu Somapangu, MSc project, University of Hertfordshire
**Notebook:** [Kaggle – final-project](https://www.kaggle.com/code/himabindusomapangu/final-project)

---

## 📌 The problem
Transformer models like BERT score **over 90% accuracy** on sentiment analysis. But a single accuracy number doesn't tell you **which reviews the model gets wrong, or why**.

When companies use these models to understand customer feedback, the mistakes can lead to wrong business decisions. This project goes beyond accuracy and asks:

> **What kinds of reviews do transformer models misclassify, and do different models make the same mistakes?**

## 📂 Data
- **Amazon product reviews** (`Reviews.csv`, Kaggle). Each review has a star rating (1–5), a summary and the review text.
- I loaded the first 100,000 reviews and took a random sample of **50,000**.
- **Labels:** 1–2 stars = **Negative (0)**, 3 stars = **Neutral (1)**, 4–5 stars = **Positive (2)**
- **Input text:** `Summary + " " + Text`
- **Split:** 80% train (40,000) / 20% test (10,000), `random_state=42`
- The classes are **imbalanced**: about 77% positive, 15% negative and 8% neutral.

<img src="images/sentiment_distribution.png" width="420">

## 🛠️ Method

<img src="images/system_architecture.jpeg" width="700">

```
Reviews → clean & label → tokenise (max 128 tokens) → fine-tune 3 models → evaluate → collect errors → categorise errors
```

| Model | What it is |
|---|---|
| **BERT** (`bert-base-uncased`) | The original bidirectional transformer |
| **RoBERTa** (`roberta-base`) | BERT trained longer, on more data, with better training choices |
| **DistilBERT** (`distilbert-base-uncased`) | A smaller, faster version of BERT (knowledge distillation) |

All three models used **identical settings**, so any difference comes from the model itself:
- Hugging Face `Trainer` · 2 epochs · batch size 8 · max length 128
- Metrics: accuracy, weighted precision / recall / F1, confusion matrices, multiclass ROC curves
- **Environment:** Kaggle, 2× NVIDIA Tesla T4 GPUs, PyTorch + Hugging Face Transformers

## 📊 Results (10,000 test reviews)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **RoBERTa** | **0.9144** | **0.9113** | **0.9144** | **0.9127** |
| BERT | 0.9119 | 0.9068 | 0.9119 | 0.9088 |
| DistilBERT | 0.9066 | 0.9017 | 0.9066 | 0.9037 |

*Precision, recall and F1 are weighted averages across the 3 classes.*

- **RoBERTa** was best, but all three models were within **0.8 percentage points** of each other.
- **DistilBERT** lost only ~0.8 points of accuracy while being a much smaller, faster model, which is a good trade-off when speed matters.
### Neutral reviews are the hardest, for every model

| Recall per class | Negative | Neutral | Positive |
|---|---|---|---|
| BERT | 84.0% | **46.9%** | 97.1% |
| RoBERTa | 84.4% | **50.7%** | 97.0% |
| DistilBERT | 83.2% | **45.7%** | 96.7% |

- All three models find **only about half of the neutral (3-star) reviews**. The ROC AUC for neutral is **0.92**, compared with **0.98** for negative and positive.
- When a neutral review is wrong, it's usually predicted as **positive** (DistilBERT does this most: 245 times).

<img src="images/bert_confusion_matrix.png" width="32%"> <img src="images/roberta_confusion_matrix.png" width="32%"> <img src="images/distilbert_confusion_matrix.png" width="32%">

<img src="images/bert_roc_curve.png" width="32%"> <img src="images/roberta_roc_curve.png" width="32%"> <img src="images/distilbert_roc_curve.png" width="32%">

## 🔎 Error analysis
BERT misclassified **881** of the 10,000 test reviews. I tagged each error with a simple **keyword rule**:

| Error type (keyword rule) | Approx. share of BERT's errors |
|---|---|
| **Mixed sentiment** (contains "but" / "however") | ~76% |
| **Negation / ambiguity** (contains "not" / "never") | ~15% |
| **Other** | ~7% |
| **Emphasis / informal** (contains "!" / "...") | ~2% |

<img src="images/error_type_distribution.png" width="420">

**Patterns seen when reading the errors** (illustrative examples):

| Pattern | Example | Why the model struggles |
|---|---|---|
| Mixed opinion | *"The design is good, but the performance is terrible."* | Positive and negative points in one review |
| Sarcasm | *"Great product… stopped working in a day."* | Strong positive word, negative meaning |
| Ambiguity | *"Good, not great though."* | Could be positive or neutral |
| Informal text | *"meh… kinda gud but not rlly"* | Slang and misspellings |

⚠️ The keyword tags are a simple first step and show **patterns, not proof**. Words like "but" also appear in reviews the model gets right, so the next step is to compare these rates with the correctly classified reviews.

## 💡 Key findings
1. **High accuracy does not mean real understanding.** At ~91% accuracy, all models still miss about half of the neutral reviews.
2. **Errors are systematic, not random.** They cluster in neutral reviews and in reviews with mixed opinions ("but", "however").
3. **Better models make fewer mistakes, but the same kinds of mistakes.** RoBERTa improves neutral recall by only ~4 points and fails on the same type of review.
4. **Accuracy alone is not enough.** Error analysis shows problems that summary metrics hide.

## ⚠️ Limitations
- One dataset (Amazon product reviews), so results may differ in other domains
- Error categories come from a simple **keyword rule**, so they show patterns, not causes
- No hyperparameter tuning (2 epochs, fixed settings) because of GPU time limits
- Class imbalance was not corrected (no class weights or resampling)

## 🚀 Next steps
- Handle imbalance with class weights or oversampling of neutral reviews (the weakest class)
- Compare keyword rates in errors vs correct predictions
- Fine-tune on sarcasm-labelled data
- Use explainability tools (SHAP, attention visualisation) to see which words drive each error
- Compare against newer, larger models and LLMs (zero-shot)

## ▶️ How to run
```bash
pip install transformers datasets scikit-learn pandas numpy matplotlib seaborn wordcloud torch
```
1. Download `Reviews.csv` (Amazon reviews, Kaggle) and update the path in the first cell
2. Run on a **GPU** (Kaggle or Google Colab). Each model takes a while to train on CPU.
3. Run all cells in order: data prep → EDA → BERT → RoBERTa → DistilBERT → comparison → error analysis

## 📁 Repository structure
```
├── README.md
├── requirements.txt
├── notebooks/bert_sentiment_error_analysis.ipynb
├── images/            # charts used in this README
└── presentation/      # project slides
```

## 🧰 Tech stack
Python · PyTorch · Hugging Face Transformers · scikit-learn · Pandas · NumPy · Matplotlib · Seaborn · WordCloud
