# 🇦🇿 Azerbaijani Sentiment Analysis

> Detecting positive and negative sentiment in Azerbaijani social media and e-commerce comments using classical and transformer-based NLP models.

**UFAZ – University of French-Azerbaijani | Introduction to AI | Track B Project**

---

## 📌 Project Overview

Azerbaijani is a **low-resource language** — meaning there are very few AI tools, datasets, or pre-trained models available for it compared to English or French. This project addresses that gap by building and comparing two sentiment analysis models trained on a large dataset of real Azerbaijani comments.

Given a comment in Azerbaijani, the model predicts whether it expresses a **positive** or **negative** sentiment.

**Example:**
| Comment | Prediction |
|---|---|
| *"Bu tətbiq çox əladır, hər şey mükəmməl işləyir!"* | ✅ Positive |
| *"Bu tətbiq dəhşətdir, heç nə işləmir."* | ❌ Negative |

---

## 📊 Dataset

- **Source:** [`evrenaykac/SentimentLabeledComments`](https://github.com/evrenaykac/SentimentLabeledComments)
- **Size:** 55,673 labeled Azerbaijani comments
- **Domains:** Social media + e-commerce (two real-world domains)
- **Labels:** Binary — Positive (1) / Negative (0)
- **Label split:** ~59% positive, ~41% negative

---

## 🤖 Models

We trained and compared two approaches:

### Model 1 — TF-IDF + Logistic Regression (Baseline)
A classical NLP pipeline. Comments are converted to numerical vectors using TF-IDF (Term Frequency–Inverse Document Frequency), then a Logistic Regression classifier is trained on those vectors.

- **Accuracy: 79.50%** | **F1-Score: 79.60%**
- Training time: < 10 seconds (no GPU needed)
- Fully interpretable — you can see exactly which words drive each prediction

### Model 2 — Azerbaijani Transformer (`LocalDoc/sentiment_analysis_azerbaijani`)
A pre-trained transformer model fine-tuned specifically for the Azerbaijani language, run via HuggingFace Transformers.

- **Accuracy: 54.15%** | **F1-Score: 44.85%**
- Requires GPU for reasonable inference speed
- Underperformed due to **domain mismatch** (see Key Findings)

---

## 🔍 Key Findings

1. **The simpler model won.** TF-IDF + Logistic Regression outperformed the transformer by +25.35% accuracy. This challenges the common assumption that larger, more complex models always perform better.

2. **Domain mismatch is a real problem.** The transformer model was pre-trained on formal Azerbaijani text. Our dataset is informal social media and e-commerce comments — full of slang, typos, and colloquial expressions. This mismatch explains the performance gap.

3. **Short comments are harder to classify.** Comments under 30 characters have noticeably higher error rates for both models — there simply isn't enough context for the model to make a confident prediction.

4. **Sarcasm and mixed-sentiment text remain unsolved.** Both models struggle when a comment contains both positive and negative elements, or when the sentiment is implied rather than explicit.

5. **Azerbaijani NLP is under-researched.** The scarcity of domain-adapted pre-trained models for Azerbaijani is a bottleneck for all downstream tasks. This project contributes a reproducible evaluation pipeline for future work.

---

## 📁 Repository Structure

```
├── azerbaijani_sentiment_analysis.ipynb   # Main Colab notebook (run this)
├── README.md                              # This file
└── charts/                                # Output visualisations
    ├── label_distribution.png 
    ├── length_analysis.png 
    ├── wordclouds.png 
    ├── confusion_matrix_model1.png 
    ├── confusion_matrix_model2.png 
    ├── top_words_model1.png 
    ├── model_comparison.png
    └── error_analysis.png 
```

---

## 🚀 How to Run

1. Open [`azerbaijani_sentiment_analysis.ipynb`](./azerbaijani_sentiment_analysis.ipynb) in [Google Colab](https://colab.research.google.com)
2. Go to **Runtime → Change runtime type → T4 GPU** (required for Model 2)
3. Run all cells top to bottom
4. When prompted, upload `SentimentLabeledCommentsTwoDomainsMerged.xlsx`
5. All charts are auto-generated and can be downloaded at the end

> **Note:** The dataset file is not included in this repository. Download it from [evrenaykac/SentimentLabeledComments](https://github.com/evrenaykac/SentimentLabeledComments).

---

## 📦 Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
wordcloud
transformers
torch
openpyxl
```

All installed automatically in the first cell of the notebook.

---

## 📈 Results Summary

| Model | Accuracy | F1-Score | Training Time | GPU Required |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | **79.50%** | **79.60%** | < 10 sec | No |
| Azerbaijani Transformer | 54.15% | 44.85% | ~3 min | Yes |

---

## 🔮 Future Work

- [ ] Fine-tune the transformer model directly on this dataset to overcome domain mismatch
- [ ] Add a neutral class for 3-way classification (positive / neutral / negative)
- [ ] Build a web scraping tool to run sentiment analysis on live Azerbaijani news comment sections
- [ ] Collect domain-specific data (e.g. only e-commerce or only social media) to test domain effects
- [ ] Explore Azerbaijani-specific preprocessing (stemming, stopword removal)

---

## 👥 Team

**University:** UFAZ – University of French-Azerbaijani  
**Course:** Introduction to AI  
**Track:** B (Technical)  
**Academic Year:** 2025–2026

---

## 📄 License

This project is for educational purposes. The dataset is used under its original [MIT License](https://github.com/evrenaykac/SentimentLabeledComments/blob/main/LICENSE).

