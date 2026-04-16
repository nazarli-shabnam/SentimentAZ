import argparse
import os
import re
import time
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
    localdoc_pipe: Optional[object]
    xlm_pipe: Optional[object]
    localdoc_error: Optional[str] = None
    xlm_error: Optional[str] = None


def build_demo(models: DemoModels, startup_note: str) -> gr.Blocks:
    # Best practice for Gradio reliability: minimize custom HTML/CSS layouting.
    # Use native components that are responsive by construction to avoid overlap on different window sizes.
    def analyze(text: str, threshold: float):
        try:
            text = (text or "").strip()
            if not text:
                empty_df = pd.DataFrame(
                    columns=["model", "sentiment", "confidence", "latency_ms", "raw_label", "notes"]
                )
                return ("Please enter Azerbaijani text.", {}, empty_df, "", "")

            t0 = time.perf_counter()
            m1 = model1_predict(text, models.tfidf, models.lr_model, threshold)
            t1 = time.perf_counter()

            m2_label = "unavailable"
            m2_conf = float("nan")
            m2_lat_ms = float("nan")
            m2_raw = ""
            m2_note = models.localdoc_error or "Not loaded."
            if models.localdoc_pipe is not None:
                t2s = time.perf_counter()
                m2 = transformer_predict(text, models.localdoc_pipe, map_localdoc_label, threshold)
                t2e = time.perf_counter()
                m2_label = m2["label"]
                m2_conf = float(m2["confidence"])
                m2_lat_ms = (t2e - t2s) * 1000.0
                m2_raw = str(m2["raw_label"])
                m2_note = f"Latency: {m2_lat_ms:.0f} ms"

            m3_label = "unavailable"
            m3_conf = float("nan")
            m3_lat_ms = float("nan")
            m3_raw = ""
            m3_note = models.xlm_error or "Not loaded."
            if models.xlm_pipe is not None:
                t3s = time.perf_counter()
                m3 = transformer_predict(text, models.xlm_pipe, map_xlm_label, threshold)
                t3e = time.perf_counter()
                m3_label = m3["label"]
                m3_conf = float(m3["confidence"])
                m3_lat_ms = (t3e - t3s) * 1000.0
                m3_raw = str(m3["raw_label"])
                m3_note = f"Latency: {m3_lat_ms:.0f} ms"

            rows = [
                {
                    "model": "Model 1 (TF‑IDF + LR)",
                    "sentiment": m1["label"],
                    "confidence": float(m1["confidence"]),
                    "latency_ms": (t1 - t0) * 1000.0,
                    "raw_label": "",
                    "notes": "Token contribution explanation available below.",
                },
                {
                    "model": "Model 2 (LocalDoc)",
                    "sentiment": m2_label,
                    "confidence": m2_conf,
                    "latency_ms": m2_lat_ms,
                    "raw_label": m2_raw,
                    "notes": m2_note,
                },
                {
                    "model": "Model 3 (XLM‑R)",
                    "sentiment": m3_label,
                    "confidence": m3_conf,
                    "latency_ms": m3_lat_ms,
                    "raw_label": m3_raw,
                    "notes": m3_note,
                },
            ]
            table_df = pd.DataFrame(
                rows, columns=["model", "sentiment", "confidence", "latency_ms", "raw_label", "notes"]
            )

            viable = [
                (r["model"], r["sentiment"], r["confidence"])
                for r in rows
                if r["sentiment"] != "unavailable" and isinstance(r["confidence"], (int, float))
            ]
            top = max(viable, key=lambda x: x[2]) if viable else ("N/A", "unavailable", 0.0)

            summary = (
                f"**Input:** `{text}`  \n"
                f"**Top result (highest confidence):** {top[0]} → **{top[1]}** ({top[2]:.2%})  \n"
                f"**I’m not sure threshold:** `{threshold:.2f}`"
            )

            label_out = {"positive": 0.0, "negative": 0.0, "uncertain": 0.0, "unavailable": 0.0}
            label_out[m1["label"]] = float(m1["confidence"])

            explanation = (
                f"Cleaned text: `{m1['cleaned_text']}`\n\n"
                f"{m1['explanation']}"
            )

            debug = (
                "If you see `unavailable` for Model 2/3, it failed to load.\n"
                "For LocalDoc, install tokenizer deps with: `python -m pip install sentencepiece tiktoken`.\n"
                "You can run Model 1 only: `python live_demo_ui.py --no-transformers ...`"
            )

            return summary, label_out, table_df, explanation, debug
        except Exception as e:
            empty_df = pd.DataFrame(
                columns=["model", "sentiment", "confidence", "latency_ms", "raw_label", "notes"]
            )
            return (
                "Analysis failed. See Debug / notes.",
                {},
                empty_df,
                "",
                f"Exception: {type(e).__name__}: {e}",
            )

    # Uncodixfy: keep the UI calm and “normal” (no loud accent hues).
    # Prefer a neutral theme over indigo/blue defaults.
    # Use a theme with a visible primary button color.
    with gr.Blocks(title="SentimentAZ Live Demo", theme=gr.themes.Soft(primary_hue="emerald")) as demo:
        gr.Markdown("## SentimentAZ Live Demo")
        gr.Markdown("Side-by-side sentiment predictions with confidence and abstention.")

        with gr.Tabs():
            with gr.Tab("Analyze"):
                gr.Markdown(f"Startup status: {startup_note}")
                with gr.Row():
                    with gr.Column(scale=3):
                        text = gr.Textbox(
                            label="Text to analyze (Azerbaijani)",
                            lines=5,
                            placeholder="Məsələn: Bu tətbiq çox yaxşıdır, amma bəzən gec açılır.",
                        )
                        threshold = gr.Slider(
                            minimum=0.3,
                            maximum=0.95,
                            value=UNCERTAINTY_DEFAULT,
                            step=0.01,
                            label="I’m not sure threshold",
                            info="If confidence is below this, the model returns uncertain.",
                        )
                        run = gr.Button("Analyze", variant="primary")
                        with gr.Accordion("Examples", open=True):
                            examples = [
                                "Bu tətbiq çox əladır, hər şey mükəmməl işləyir!",
                                "Bu tətbiq dəhşətdir, heç nə işləmir.",
                                "Yaxşıdır da… guya. (ironik)",
                                "Superdi, amma support tam bərbaddır.",
                            ]
                            gr.Examples(examples=examples, inputs=[text])

                    with gr.Column(scale=4):
                        out_summary = gr.Markdown()
                        out_label = gr.Label(label="Model 1 (TF‑IDF + LR) probabilities", num_top_classes=3)
                        out_table = gr.Dataframe(
                            headers=["model", "sentiment", "confidence", "latency_ms", "raw_label", "notes"],
                            label="Side-by-side comparison",
                            interactive=False,
                        )
                        with gr.Accordion("Explanation (Model 1)", open=True):
                            out_explanation = gr.Markdown()
                        with gr.Accordion("Debug / notes", open=False):
                            out_debug = gr.Markdown()

                run.click(
                    analyze,
                    inputs=[text, threshold],
                    outputs=[out_summary, out_label, out_table, out_explanation, out_debug],
                )

            with gr.Tab("About"):
                gr.Markdown(
                    "### How to read this demo\n"
                    "- **Confidence** is the model’s internal score for its top label.\n"
                    "- The **I’m not sure threshold** controls abstention: higher = fewer wrong confident answers, but more `uncertain`.\n"
                    "- The table shows **all models side-by-side** with optional raw labels.\n"
                )
    # Queue makes long-running CPU inference feel responsive.
    demo.queue(default_concurrency_limit=1)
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
    parser.add_argument(
        "--no-transformers",
        action="store_true",
        help="Run UI with Model 1 only (skip loading transformer models).",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    tfidf, lr_model, note = load_or_train_lr(args.model_path, args.vectorizer_path, args.dataset)

    localdoc_pipe = None
    xlm_pipe = None
    localdoc_error = None
    xlm_error = None

    if not args.no_transformers:
        try:
            localdoc_pipe = pipeline(
                "text-classification",
                model="LocalDoc/sentiment_analysis_azerbaijani",
                device=-1,
            )
        except Exception as e:  # keep UI usable even when optional deps are missing
            localdoc_error = (
                "Tokenizer dependency missing. Install with: "
                "`python -m pip install sentencepiece tiktoken` "
                f"(details: {type(e).__name__}: {e})"
            )

        try:
            xlm_pipe = pipeline(
                "text-classification",
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
                device=-1,
            )
        except Exception as e:
            xlm_error = f"Failed to load XLM-R pipeline ({type(e).__name__}: {e})"
    demo = build_demo(
        DemoModels(
            tfidf=tfidf,
            lr_model=lr_model,
            localdoc_pipe=localdoc_pipe,
            xlm_pipe=xlm_pipe,
            localdoc_error=localdoc_error,
            xlm_error=xlm_error,
        ),
        startup_note=note + (" Transformers loaded." if not args.no_transformers else " Transformers disabled."),
    )
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
