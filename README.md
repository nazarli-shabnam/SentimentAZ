# 🇦🇿 Azerbaijani Sentiment Analysis

> Detecting positive and negative sentiment in Azerbaijani social media and e-commerce comments using classical and transformer-based NLP models.

**UFAZ – University of French-Azerbaijani | Introduction to AI | Track B Project**

---

## 📌 Project Overview

Azerbaijani is a **low-resource language** — meaning there are very few AI tools, datasets, or pre-trained models available for it compared to English or French. This project addresses that gap by building and comparing **three** sentiment analysis models trained (or evaluated) on a large dataset of real Azerbaijani comments.

Given a comment in Azerbaijani, the models predict whether it expresses **positive** or **negative** sentiment. We also report **uncertain** predictions when model confidence is below a threshold.

**Example:**
| Comment | Prediction |
|---|---|
| *"Bu tətbiq çox əladır, hər şey mükəmməl işləyir!"* | ✅ Positive |
| *"Bu tətbiq dəhşətdir, heç nə işləmir."* | ❌ Negative |

---

## 📊 Dataset

- **Source:** [`evrenaykac/SentimentLabeledComments`](https://github.com/evrenaykac/SentimentLabeledComments)
- **File:** `SentimentLabeledCommentsTwoDomainsMerged.xlsx`
- **Size:** ~55,673 labeled Azerbaijani comments (after cleaning, slightly fewer)
- **Domains:** Social media + e-commerce (two real-world domains)
- **Labels:** Binary — Positive (1) / Negative (0)
- **Label split:** ~59% positive, ~41% negative
- **Split:** 80% train / 20% test, stratified

---

## 🧹 Preprocessing

- **Text cleaning:** Remove URLs, punctuation, emojis, numbers; lowercase; normalize whitespace.
- **Azerbaijani suffix stripping:** Light stemming via regex (stems ≥3 chars) for suffixes like `-lar`, `-lər`, `-dan`, `-dən`, `-dır`, `-dir`, `-nın`, `-nin`, `-ın`, `-in`, `-da`, `-də`.
- **Azerbaijani stopwords:** ~65 common words (conjunctions, pronouns, etc.) passed to TF-IDF. Negation words like *deyil*, *yox*, *xeyr* are **not** removed so sentiment is preserved.
- **Filtering:** Comments with ≤3 characters after cleaning are dropped.

---

## 🤖 Models

We train or load **three** models and compare them on the **full test set**.

### Model 1 — TF-IDF + Logistic Regression (Baseline)
Classical NLP pipeline: TF-IDF vectorization (20k features, unigrams + bigrams, min_df=2, Azerbaijani stopwords) → Logistic Regression (balanced class weights, max_iter=1000).

- **Accuracy / F1:** Reported per run; typically ~79–80% on test set.
- **5-fold stratified cross-validation:** Mean accuracy ± std and 95% CI are reported; avoids overfitting to a single split.
- **Training time:** < 10 seconds (no GPU).
- **Interpretable:** Top positive/negative words and confusion matrix are shown.

### Model 2 — Azerbaijani Transformer (`LocalDoc/sentiment_analysis_azerbaijani`)
Pre-trained transformer fine-tuned for Azerbaijani sentiment, via HuggingFace `text-classification` pipeline (max_length=512, truncation=True).

- **Accuracy / F1:** Varies; often lower than Model 1 due to **domain mismatch** (formal pre-training vs informal comments).
- **Evaluation:** Full test set in batches (e.g. batch_size=64).
- **Runtime:** GPU (e.g. T4) recommended; ~5–10 min for full test set.

### Model 3 — XLM-RoBERTa Multilingual (`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`)
Multilingual sentiment model (Positive / Negative / Neutral). Used for binary comparison by **excluding** neutral predictions from accuracy (neutral count reported separately).

- **Accuracy / F1:** On non-neutral test samples only.
- **Runtime:** GPU recommended; similar to Model 2.

---

## 📈 Outputs & Charts

All figures are saved under `charts/`:

- `label_distribution.png` — Bar + pie of positive/negative counts
- `length_analysis.png` — Comment length and word count by sentiment
- `wordclouds.png` — Most frequent words per sentiment
- `confusion_matrix_model1.png` — Model 1 confusion matrix
- `top_words_model1.png` — Top 15 words for positive/negative (Model 1)
- `cross_validation.png` — 5-fold CV accuracy per fold
- `confusion_matrix_model2.png` — Model 2 confusion matrix
- `confusion_matrix_model3.png` — Model 3 confusion matrix (non-neutral only)
- `model_comparison.png` — Accuracy, Precision, Recall, F1 for all three models
- `error_analysis.png` — Error rate by comment length for all three models
- `calibration.png` — Reliability diagram and confidence histogram (Model 1)
- `scan_result.png` — Sentiment breakdown of a scanned URL
- `report.html` — Standalone HTML report with all charts embedded

Uncertainty: predictions with confidence below 0.6 (and Model 3 neutrals) are labeled **Uncertain**. Counts are reported in the comparison section.

---

## 📁 Repository Structure

```
├── azerbaijani_sentiment_analysis.ipynb            # Main Colab notebook (run this)
├── SentimentLabeledCommentsTwoDomainsMerged.xlsx    # Dataset (~55k labeled comments)
├── README.md                                        # This file
├── LICENSE                                          # MIT
├── .gitignore                                       # Ignores generated outputs
└── charts/                                          # Generated outputs (gitignored)
    ├── label_distribution.png
    ├── length_analysis.png
    ├── wordclouds.png
    ├── confusion_matrix_model1.png
    ├── top_words_model1.png
    ├── cross_validation.png
    ├── confusion_matrix_model2.png
    ├── confusion_matrix_model3.png
    ├── model_comparison.png
    ├── error_analysis.png
    ├── calibration.png
    ├── scan_result.png
    ├── scan_results.csv
    └── report.html
```

---

## 🚀 How to Run

1. Open [`azerbaijani_sentiment_analysis.ipynb`](./azerbaijani_sentiment_analysis.ipynb) in [Google Colab](https://colab.research.google.com).
2. **Runtime → Change runtime type → T4 GPU** (needed for Models 2 and 3).
3. Run all cells from top to bottom.
4. When prompted, upload `SentimentLabeledCommentsTwoDomainsMerged.xlsx` (or, outside Colab, enter the file path when asked).
5. Optional: after training, the notebook can save Model 1 to Google Drive.
6. Charts are written to `charts/` and can be downloaded at the end.
7. Section 13 launches a **Gradio web UI** with a shareable public link.
8. Section 14 exports a standalone **HTML report** with all charts embedded.

---

## 📦 Dependencies

Installed in the first cell of the notebook:

- pandas, numpy, openpyxl  
- scikit-learn, matplotlib, seaborn, wordcloud  
- transformers, torch  
- requests, beautifulsoup4 (URL scanner)
- gradio (interactive demo)

---

## 🔍 Key Findings

1. **Simpler model often wins.** TF-IDF + Logistic Regression frequently outperforms the Azerbaijani transformer on this dataset, highlighting **domain mismatch** (formal vs informal text).
2. **Short comments are harder.** Error rates tend to be higher for comments under ~30 characters.
3. **Sarcasm and mixed sentiment** remain challenging for all models.
4. **Azerbaijani NLP is under-resourced.** Few domain-adapted models exist; this project provides a reproducible pipeline and fair comparison.
5. **Uncertainty and neutrals.** Low-confidence and (for Model 3) neutral predictions are reported separately for a more realistic view of performance.

---

## 🔮 Future Work

- Fine-tune the transformer (or XLM-RoBERTa) directly on this dataset to reduce domain mismatch.
- Add a dedicated neutral class with labeled data.
- Expand Azerbaijani preprocessing (better stemming, transliteration for Cyrillic).
- Real-time social media monitoring and brand sentiment tracking.

---

## 👥 Team

**University:** UFAZ – University of French-Azerbaijani  
**Course:** Introduction to AI  
**Track:** B (Technical)  
**Academic Year:** 2025–2026

---

## 📄 License

This project is licensed under the [MIT License](./LICENSE). The dataset is under its original [MIT License](https://github.com/evrenaykac/SentimentLabeledComments/blob/main/LICENSE).
