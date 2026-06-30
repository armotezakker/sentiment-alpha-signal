"""
sentiment_finbert.py — FinBERT sentiment scoring (ProsusAI/finbert).

FinBERT is BERT fine-tuned on ~10k financial sentences from Financial PhraseBank
and earnings call transcripts. It classifies text as positive / negative / neutral.

Score returned: P(positive) - P(negative), range (-1, 1).
Positive score -> bullish tone. Negative score -> bearish tone. Near 0 -> neutral.

Model card: https://huggingface.co/ProsusAI/finbert
"""

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

_MODEL_NAME = "ProsusAI/finbert"
_tokenizer = None
_model = None
_pos_idx: int | None = None
_neg_idx: int | None = None


def _load_model() -> None:
    global _tokenizer, _model, _pos_idx, _neg_idx
    if _model is not None:
        return
    print(f"Loading {_MODEL_NAME} (first run downloads ~440 MB) …", flush=True)
    _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    _model = AutoModelForSequenceClassification.from_pretrained(_MODEL_NAME)
    _model.eval()
    # Determine label indices from model config — avoids hard-coding
    id2label: dict[int, str] = _model.config.id2label
    _pos_idx = next(k for k, v in id2label.items() if v.lower() == "positive")
    _neg_idx = next(k for k, v in id2label.items() if v.lower() == "negative")
    print(f"FinBERT ready. Labels: {id2label}")


def score_headline_finbert(text: str) -> float:
    """
    FinBERT sentiment score for a single headline.

    Returns P(positive) - P(negative) in (-1, 1).
    For batch processing prefer score_all_headlines_finbert — it is ~10x faster.
    """
    _load_model()
    if not text or not text.strip():
        return 0.0
    inputs = _tokenizer(
        text, return_tensors="pt", truncation=True, max_length=512
    )
    with torch.no_grad():
        logits = _model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze()
    return float(probs[_pos_idx] - probs[_neg_idx])


def score_all_headlines_finbert(
    df: pd.DataFrame,
    batch_size: int = 32,
) -> pd.DataFrame:
    """
    Batch-score all headlines with FinBERT.

    Batching amortises tokenization and GPU/CPU overhead.
    Expects columns: headline, ticker, timestamp.
    Returns df with added finbert_score column; saves CSVs.
    """
    _load_model()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model.to(device)
    if device.type == "cuda":
        print(f"FinBERT running on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("FinBERT running on CPU (no GPU detected — expect ~1-2 min for large batches)")

    texts = df["headline"].fillna("").tolist()
    scores: list[float] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = _tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(device)
        with torch.no_grad():
            logits = _model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        batch_scores = (probs[:, _pos_idx] - probs[:, _neg_idx]).cpu().tolist()
        scores.extend(batch_scores)
        done = min(i + batch_size, len(texts))
        print(f"  FinBERT: {done}/{len(texts)} headlines scored", flush=True)

    df = df.copy()
    df["finbert_score"] = scores

    row_path = "data/finbert_sentiment.csv"
    df[["ticker", "timestamp", "headline", "finbert_score"]].to_csv(row_path, index=False)
    print(f"Saved FinBERT scores ({len(df):,} rows) → {row_path}")

    daily = (
        df.assign(date=pd.to_datetime(df["timestamp"], utc=True).dt.date)
          .groupby(["ticker", "date"])["finbert_score"]
          .mean()
          .reset_index()
          .rename(columns={"finbert_score": "finbert_mean_score"})
    )
    daily_path = "data/finbert_sentiment_daily.csv"
    daily.to_csv(daily_path, index=False)
    print(f"Saved daily FinBERT aggregates ({len(daily):,} ticker-days) → {daily_path}")
    return df
