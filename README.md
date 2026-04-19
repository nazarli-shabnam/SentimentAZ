# SentimentAZ: Azerbaijani Sentiment Analysis

SentimentAZ is a machine learning project for binary sentiment classification on Azerbaijani user-generated text. It compares a classical baseline (TF-IDF + Logistic Regression) with two transformer models and reports uncertainty-aware results.

## Project Scope

- Language: Azerbaijani (low-resource NLP setting)
- Task: binary sentiment classification (`positive` / `negative`)
- Data source: social media and e-commerce comments
- Primary environment: Google Colab (GPU recommended for transformer inference)

## What This Project Implements

### Data and preprocessing

- Loads `SentimentLabeledCommentsTwoDomainsMerged.xlsx` (about 55k labeled rows).
- Cleans text (URLs, punctuation, emojis, numbers, whitespace normalization, lowercase).
- Applies light Azerbaijani suffix stripping with a minimum stem length.
- Uses Azerbaijani stopwords for the TF-IDF model while preserving key negation words.
- Splits data with stratified 80/20 train/test.

### Models

1. **Model 1:** TF-IDF + Logistic Regression (trained in notebook)
2. **Model 2:** `LocalDoc/sentiment_analysis_azerbaijani` (transformer inference)
3. **Model 3:** `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` (transformer inference)

Notes:

- Models 2 and 3 can output neutral/low-confidence results that are treated as uncertain for safer usage.
- Model comparison is done on the full test set, with neutral handling reported explicitly.

### Evaluation and analysis

- Accuracy, precision, recall, F1
- Confusion matrices for all models
- 5-fold stratified cross-validation for Model 1
- Error analysis by comment length
- Confidence calibration plot and Brier score (Model 1)
- Uncertainty counts using a fixed confidence threshold

### Practical outputs

- URL scanner (extract text from a page and analyze sentiment)
- Gradio interface for interactive testing
- Standalone HTML report with embedded charts

## Colab Workflow and Persistence

This repository is designed to run in Colab when local RAM is limited.

- Colab affects compute resources (RAM/GPU/speed), not ML logic.
- Runtime memory is temporary: in-memory model objects are lost when the session ends.
- Persisted artifacts survive only if saved explicitly:
  - Model 1 can be saved with `joblib` to Google Drive or local `models/`.
  - Charts and generated files are written to `charts/`.

## Repository Structure

```text
.
|-- azerbaijani_sentiment_analysis.ipynb
|-- live_demo_ui.py
|-- README.md
|-- pyproject.toml
|-- uv.lock
|-- .gitignore
|-- LICENSE
`-- charts/ (generated outputs, ignored by git)
```

## How To Run

1. Open `azerbaijani_sentiment_analysis.ipynb` in Google Colab.
2. (Recommended) Set runtime to GPU (`T4` or equivalent).
3. Run cells from top to bottom.
4. Upload the dataset CSV file when prompted (`SentimentLabeledCommentsTwoDomainsMerged.csv` — produced from the upstream `.xlsx` via `python convert_to_csv.py`).
5. Optionally save Model 1 artifacts (`joblib`) to Drive/local path.
6. Export charts/report from `charts/`.

### Run the live demo UI

The repository now includes a standalone local UI. Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```powershell
# One-time: create .venv and install locked deps from pyproject.toml + uv.lock
uv sync

# Launch the demo
uv run live_demo_ui.py --dataset "C:\path\to\SentimentLabeledCommentsTwoDomainsMerged.csv"
```

`uv run` automatically uses the project's `.venv`, so you don't need to activate it manually.

Notes:

- If `models/lr_model.joblib` and `models/tfidf_vectorizer.joblib` exist, Model 1 loads from disk.
- If they do not exist, the script trains Model 1 from `--dataset` and saves those artifacts.
- The app shows side-by-side results for all 3 models, confidence scores, an "I'm not sure" threshold, and token-level explanation for Model 1.
- You can run the UI with Model 1 only using `--no-transformers`.

## Dependencies

Declared in `pyproject.toml` and fully pinned in `uv.lock`:

- `pandas`, `numpy`, `scikit-learn`, `scipy`
- `matplotlib`, `seaborn`, `wordcloud`
- `transformers`, `torch`, `sentencepiece`, `tiktoken`
- `requests`, `beautifulsoup4`
- `openpyxl`, `gradio`, `joblib`

To add a dependency: `uv add <package>`. To upgrade and re-lock: `uv lock --upgrade`.

## Current Status

- Baseline pipeline and comparison notebook are functional.
- Cross-validation, uncertainty handling, calibration, scanner, and report export are implemented.
- Next priorities are tracked in `plan.md`.

## License

Code is licensed under the MIT License (`LICENSE`).
Dataset license follows the original upstream repository:
<https://github.com/evrenaykac/SentimentLabeledComments/blob/main/LICENSE>
