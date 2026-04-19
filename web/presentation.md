---
marp: true
theme: default
paginate: true
size: 16:9
title: SentimentAZ
style: |
  section {
    font-family: 'Segoe UI', system-ui, sans-serif;
    font-size: 26px;
  }
  h1 { color: #1f6feb; }
  h2 { color: #1f6feb; }
  code { background: #f3f4f6; padding: 0 4px; border-radius: 3px; }
  .muted { color: #6b7280; }
---

# SentimentAZ
## Binary sentiment classification for Azerbaijani text

UFAZ, Introduction to AI. Track B final project.

<span class="muted">A comparison of a TF-IDF baseline and two pretrained transformer models on roughly 55,000 Azerbaijani comments.</span>

---

## The problem

Azerbaijani is a low-resource language, with limited curated NLP datasets and few publicly available pretrained models. Sentiment analysis of user comments has direct applications in product reviews, moderation, and customer feedback.

The research question was straightforward: how does a classical TF-IDF baseline compare to pretrained transformer models when both are evaluated on Azerbaijani?

---

## Dataset

![bg right:45% fit](charts/label_distribution.png)

The corpus contains around 55,000 labeled comments drawn from two domains: social media posts and e-commerce product reviews. Each comment has a binary label, positive or negative. The source is the `evrenaykac/SentimentLabeledComments` repository, which merges the two domains into a single split.

After cleaning, the class distribution remained close to balanced, so no resampling was applied.

---

## Comment length distribution

![bg right:50% fit](charts/length_analysis.png)

Most comments are short, typically one or two sentences. The length distributions for positive and negative examples overlap substantially. As the error analysis later shows, very short comments are also the hardest to classify, because they contain less lexical signal.

---

## Preprocessing

- URLs, punctuation, and digits are stripped; text is lowercased.
- A light suffix stripper is applied with a minimum stem length of three characters. For example, `kitablarım` becomes `kitab`. This is a heuristic, not a full morphological analyzer.
- Azerbaijani stopwords are removed, with one important exception. The negation words `deyil`, `yox`, `xeyr`, and `heç` are kept in the vocabulary. Removing them would flip the meaning of phrases such as *yaxşı deyil* ("not good"), so their retention is essential.
- Rows with fewer than three characters after cleaning are dropped.

---

## Vocabulary by class

![bg fit](charts/wordclouds.png)

---

## The three models

1. **TF-IDF + Logistic Regression.** Trained locally. Uses unigrams and bigrams, a vocabulary of 20,000 features, and `class_weight="balanced"`.
2. **`LocalDoc/sentiment_analysis_azerbaijani`.** A transformer fine-tuned specifically for Azerbaijani sentiment, accessed through the `transformers` pipeline API.
3. **`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`.** A multilingual XLM-RoBERTa model fine-tuned on Twitter sentiment across many languages.

All three are evaluated on the same stratified 80/20 test split.

---

## Model 1: TF-IDF + Logistic Regression

![bg right:50% fit](charts/confusion_matrix_model1.png)

The classical baseline is the cheapest model to train and the only one that runs comfortably on a CPU. It also has a property that is useful for this project: every prediction is explainable through the coefficients of the regression, which lets us read off the tokens that pushed a prediction toward positive or negative.

---

## Which tokens drive the predictions

![bg fit](charts/top_words_model1.png)

---

## Stratified 5-fold cross-validation (Model 1)

![bg right:50% fit](charts/cross_validation.png)

The accuracy from a single train/test split depends on the specific examples assigned to each side. Stratified 5-fold cross-validation reports a mean and a confidence interval across folds. The variance between folds is small, which suggests the reported accuracy for Model 1 is not an artifact of one particular split.

---

## Model 2: Azerbaijani transformer

![bg right:50% fit](charts/confusion_matrix_model2.png)

`LocalDoc/sentiment_analysis_azerbaijani` outputs three labels: `LABEL_0`, `LABEL_1`, and `LABEL_2`. We map `LABEL_2` to positive, `LABEL_0` to negative, and `LABEL_1` to uncertain. Because the task is binary, neutral predictions count as errors in the direct comparison against Model 1.

---

## Model 3: multilingual XLM-RoBERTa

![bg right:50% fit](charts/confusion_matrix_model3.png)

`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` is not trained specifically on Azerbaijani. It learned Azerbaijani as one of roughly 100 languages during multilingual pretraining. The model outputs `positive`, `negative`, and `neutral` directly. It is included to test whether cross-lingual scale can substitute for language-specific fine-tuning.

---

## Side-by-side results

![bg fit](charts/model_comparison.png)

---

## Where the models fail

![bg right:50% fit](charts/error_analysis.png)

Errors concentrate on short comments of fewer than about five tokens across all three models. Sarcasm and comments that mix positive and negative statements, such as *yaxşıdır amma bərbaddır* ("it's good but terrible"), are ambiguous for human annotators as well. The transformers tend to perform better on longer, more nuanced comments, while the baseline performs better on short keyword-heavy cases.

---

## Abstention as an explicit output

When the top-label confidence falls below a chosen threshold, the model returns `uncertain` instead of a binary label. The default threshold is 0.60, and it is adjustable in the interactive demo.

The reasoning is simple. A binary answer on a low-confidence input produces confident errors, which are harder to detect in practice than an explicit report of uncertainty. Evaluation reports the counts of positive, negative, and uncertain predictions separately rather than collapsing them into two classes.

---

## Calibration

For Model 1 we produced a reliability diagram and computed the Brier score. The goal was to check that predicted probabilities correspond to empirical frequencies, so that a reported confidence of 0.9 corresponds to an accuracy of approximately 0.9 on similar examples. Without this, the abstention threshold would be applied to probabilities that do not match real accuracy, which would make its behavior unpredictable.

---

## Live URL scanner

![bg right:50% fit](charts/scan_result.png)

The notebook includes a small scanner that takes an arbitrary URL, extracts the page text, cleans it, and runs it through all three models. Results are written to `charts/scan_results.csv`. The scanner verifies that the pipeline functions on out-of-distribution text rather than on the test set alone.

---

## Live demo UI

`live_demo_ui.py` is a standalone Gradio application that can be launched locally with `uv run`. It shows predictions from all three models side by side, together with confidence scores, an adjustable uncertainty threshold, and the token-level explanation from Model 1. If the optional tokenizer dependencies `sentencepiece` or `tiktoken` are missing, the application can be run with `--no-transformers`, and the baseline model continues to work.

---

## Conclusions

- The TF-IDF baseline is competitive on in-domain comments. In this setting, careful preprocessing contributes more to accuracy than model sophistication does.
- The transformer models are stronger on longer and more nuanced text, where lexical cues alone are insufficient.
- The most consequential preprocessing decision was retaining Azerbaijani negation words in the vocabulary.
- Abstention and per-token explanations make the predictions easier to audit.

---

## Thank you

Repository: `SentimentAZ`
Live demo: `uv run live_demo_ui.py --dataset <path-to-csv>`
