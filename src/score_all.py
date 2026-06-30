"""Score all headlines in data/news_headlines.csv with LM and FinBERT."""
import sys, os
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sentiment_naive import score_all_headlines
from sentiment_finbert import score_all_headlines_finbert

df = pd.read_csv("data/news_headlines.csv")
print(f"Loaded {len(df):,} headlines\n")

df = score_all_headlines(df)
df = score_all_headlines_finbert(df)

out = df[["ticker", "timestamp", "headline", "naive_score", "finbert_score"]].copy()
out = out.rename(columns={"naive_score": "lm_score", "timestamp": "date"})
out["date"] = pd.to_datetime(out["date"], utc=True).dt.date
out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
out.to_csv("data/sentiment_scores.csv", index=False)
print(f"\nSaved {len(out):,} rows → data/sentiment_scores.csv")
