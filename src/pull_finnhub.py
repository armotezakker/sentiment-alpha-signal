"""One-shot Finnhub headline pull — run from the project root."""
import os, time, requests, pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
api_key = os.environ["FINNHUB_API_KEY"]

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "TSLA", "META", "AMD",  "NFLX", "JPM",
    "GME",  "AMC",  "PLTR", "COIN", "RIVN",
]

end_dt   = datetime.utcnow()
start_dt = end_dt - timedelta(days=30)
base_url = "https://finnhub.io/api/v1/company-news"

records = []
for ticker in TICKERS:
    params = {
        "symbol": ticker,
        "from":   start_dt.strftime("%Y-%m-%d"),
        "to":     end_dt.strftime("%Y-%m-%d"),
        "token":  api_key,
    }
    resp = requests.get(base_url, params=params, timeout=15)
    resp.raise_for_status()
    articles = resp.json()
    for a in articles:
        ts = a.get("datetime", 0)
        records.append({
            "ticker":    ticker,
            "timestamp": datetime.utcfromtimestamp(ts) if ts else pd.NaT,
            "headline":  a.get("headline", ""),
            "summary":   a.get("summary", ""),
            "source":    a.get("source", ""),
            "url":       a.get("url", ""),
        })
    print(f"  {ticker:5s}: {len(articles):4d} articles", flush=True)
    time.sleep(1.1)

df = pd.DataFrame(records).dropna(subset=["headline"])
df = df[df["headline"].str.strip() != ""]
df = df.sort_values("timestamp").reset_index(drop=True)
df.to_csv("data/news_headlines.csv", index=False)

print(f"\nTotal headlines : {len(df):,}")
print(f"Oldest          : {df['timestamp'].min()}")
print(f"Newest          : {df['timestamp'].max()}")
print(f"Tickers covered : {df['ticker'].nunique()}/15")
print(f"\nPer-ticker counts:")
print(df.groupby('ticker').size().sort_values(ascending=False).to_string())
