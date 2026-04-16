import argparse
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gradio as gr
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import pipeline


AZ_STOPWORDS = [
    "və", "bu", "bir", "da", "də", "ki", "o", "nə", "üçün", "ilə",
    "mən", "sən", "biz", "siz", "onlar", "amma", "ya", "yaxud",
    "sonra", "əgər", "həm", "belə", "çünki", "kimi", "olan", "olur",
    "idi", "isə", "olanlar", "olaraq", "edən", "edir", "edib", "etdi",
    "mı", "mi", "mu", "mü", "ilə", "haqqında", "üzrə", "daha", "çox",
    "az", "hər", "heç", "biraz", "yenə", "bəlkə", "elə", "belə", "sonra",
    "indi", "orada", "burada", "hansı", "kim", "nəyi", "niyə", "necə",
]
NEGATION_WORDS = {"deyil", "yox", "xeyr", "heç"}
AZ_STOPWORDS = [w for w in AZ_STOPWORDS if w not in NEGATION_WORDS]

SUFFIX_PATTERN = r"\b(\w{3,}?)(ları|ləri|lar|lər|dan|dən|dır|dir|nın|nin|ın|in|da|də)\b"
UNCERTAINTY_DEFAULT = 0.60


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    text = re.sub(SUFFIX_PATTERN, r"\1", text)
    return text


def load_dataset(dataset_path: str) -> pd.DataFrame:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    df = pd.read_excel(dataset_path, header=None, names=["comment", "label"])
    df["clean_comment"] = df["comment"].apply(clean_text)
    df = df[df["clean_comment"].str.len() > 3].reset_index(drop=True)
    return df


def train_lr_pipeline(dataset_path: str) -> Tuple[TfidfVectorizer, LogisticRegression]:
    df = load_dataset(dataset_path)
    x = df["clean_comment"]
    y = df["label"]
    x_train, _, y_train, _ = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    tfidf = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words=AZ_STOPWORDS,
    )
    x_train_tfidf = tfidf.fit_transform(x_train)
    lr_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_model.fit(x_train_tfidf, y_train)
    return tfidf, lr_model


def load_or_train_lr(
    model_path: str,
    vectorizer_path: str,
    dataset_path: Optional[str] = None,
) -> Tuple[TfidfVectorizer, LogisticRegression, str]:
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        lr_model = joblib.load(model_path)
        tfidf = joblib.load(vectorizer_path)
        return tfidf, lr_model, "Loaded local Model 1 artifacts."

    if not dataset_path:
        raise RuntimeError(
            "Model artifacts not found. Provide --dataset to train Model 1 automatically."
        )

    tfidf, lr_model = train_lr_pipeline(dataset_path)
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(lr_model, model_path)
    joblib.dump(tfidf, vectorizer_path)
    return tfidf, lr_model, "Trained and saved local Model 1 artifacts."


def model1_predict(
    text: str,
    tfidf: TfidfVectorizer,
    lr_model: LogisticRegression,
    threshold: float,
) -> Dict[str, object]:
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    probs = lr_model.predict_proba(vec)[0]
    pred = int(probs.argmax())
    conf = float(probs[pred])
    label = "positive" if pred == 1 else "negative"
    if conf < threshold:
        label = "uncertain"

    feature_names = tfidf.get_feature_names_out()
    coef = lr_model.coef_[0]
    dense = vec.toarray()[0]
    active_ids = dense.nonzero()[0]
    contributions: List[Tuple[str, float]] = [
        (feature_names[i], float(dense[i] * coef[i])) for i in active_ids
    ]
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    top = contributions[:6]

    explanation = []
    for token, score in top:
        direction = "positive" if score >= 0 else "negative"
        explanation.append(f"- `{token}` -> {direction} signal ({score:.4f})")
    return {
        "cleaned_text": cleaned,
        "label": label,
        "confidence": conf,
        "explanation": "\n".join(explanation) if explanation else "- No strong token contribution found.",
    }


def map_localdoc_label(raw_label: str) -> int:
    if raw_label == "LABEL_2":
        return 1
    if raw_label == "LABEL_0":
        return 0
    return -1


def map_xlm_label(raw_label: str) -> int:
    lower = raw_label.lower()
    if "positive" in lower:
        return 1
    if "negative" in lower:
        return 0
    return -1


def transformer_predict(
    text: str,
    model_pipe,
    label_mapper,
    threshold: float,
) -> Dict[str, object]:
    result = model_pipe(text, truncation=True, max_length=512)[0]
    pred = label_mapper(result["label"])
    score = float(result["score"])
    if pred == 1:
        label = "positive"
    elif pred == 0:
        label = "negative"
    else:
        label = "uncertain"
    if score < threshold:
        label = "uncertain"
    return {
        "label": label,
        "confidence": score,
        "raw_label": result["label"],
    }


@dataclass
class DemoModels:
    tfidf: TfidfVectorizer
    lr_model: LogisticRegression
    localdoc_pipe: object
    xlm_pipe: object


def build_demo(models: DemoModels, startup_note: str) -> gr.Blocks:
    def analyze(text: str, threshold: float):
        text = (text or "").strip()
        if not text:
            return "Please enter Azerbaijani text.", "", "", ""

        m1 = model1_predict(text, models.tfidf, models.lr_model, threshold)
        m2 = transformer_predict(text, models.localdoc_pipe, map_localdoc_label, threshold)
        m3 = transformer_predict(text, models.xlm_pipe, map_xlm_label, threshold)

        summary = (
            f"### Side-by-side model results\n"
            f"- **Threshold:** `{threshold:.2f}`\n"
            f"- **Input:** `{text}`\n\n"
            f"| Model | Sentiment | Confidence |\n"
            f"|---|---|---|\n"
            f"| Model 1 (TF-IDF + LR) | **{m1['label']}** | {m1['confidence']:.2%} |\n"
            f"| Model 2 (LocalDoc) | **{m2['label']}** | {m2['confidence']:.2%} |\n"
            f"| Model 3 (XLM-R) | **{m3['label']}** | {m3['confidence']:.2%} |\n"
        )
        explanation = (
            f"### Model 1 explanation (token contributions)\n"
            f"Cleaned text: `{m1['cleaned_text']}`\n\n"
            f"{m1['explanation']}"
        )
        details2 = f"Raw label: `{m2['raw_label']}`"
        details3 = f"Raw label: `{m3['raw_label']}`"
        return summary, explanation, details2, details3

    with gr.Blocks(title="SentimentAZ Live Demo") as demo:
        gr.Markdown(
            "# SentimentAZ Live Demo\n"
            "Type Azerbaijani text to see side-by-side predictions, confidence, and explanation."
        )
        gr.Markdown(f"Startup status: {startup_note}")
        with gr.Row():
            text = gr.Textbox(
                label="Input text",
                lines=4,
                placeholder="Məsələn: Bu tətbiq çox yaxşıdır, amma bəzən gec açılır.",
            )
            threshold = gr.Slider(
                minimum=0.3,
                maximum=0.95,
                value=UNCERTAINTY_DEFAULT,
                step=0.01,
                label="I'm not sure threshold",
            )
        run = gr.Button("Analyze")
        out_summary = gr.Markdown()
        out_explanation = gr.Markdown()
        with gr.Row():
            out_m2 = gr.Markdown()
            out_m3 = gr.Markdown()

        run.click(analyze, inputs=[text, threshold], outputs=[out_summary, out_explanation, out_m2, out_m3])
    return demo


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SentimentAZ live demo UI.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Path to dataset Excel file. Used only if local Model 1 artifacts are missing.",
    )
    parser.add_argument("--model-path", default="models/lr_model.joblib")
    parser.add_argument("--vectorizer-path", default="models/tfidf_vectorizer.joblib")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=7860, type=int)
    parser.add_argument("--share", action="store_true", help="Enable Gradio public share link.")
    return parser


def main():
    args = build_arg_parser().parse_args()

    tfidf, lr_model, note = load_or_train_lr(args.model_path, args.vectorizer_path, args.dataset)

    localdoc_pipe = pipeline(
        "text-classification",
        model="LocalDoc/sentiment_analysis_azerbaijani",
        device=-1,
    )
    xlm_pipe = pipeline(
        "text-classification",
        model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
        device=-1,
    )
    demo = build_demo(
        DemoModels(
            tfidf=tfidf,
            lr_model=lr_model,
            localdoc_pipe=localdoc_pipe,
            xlm_pipe=xlm_pipe,
        ),
        startup_note=note + " Transformers loaded.",
    )
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
