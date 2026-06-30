"""
data_loader.py — pulls news headlines and price data.

Required environment variables (set in .env):
    FINNHUB_API_KEY        — from finnhub.io free account
"""

import os
import time
import pandas as pd
import requests
import yfinance as yf
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "TSLA", "META", "AMD",  "NFLX", "JPM",
    "GME",  "AMC",  "PLTR", "COIN", "RIVN",
]


# ---------------------------------------------------------------------------
# A: News headlines via Finnhub free API
# ---------------------------------------------------------------------------

def load_news_headlines(
    tickers: list[str] | None = None,
    days_back: int = 180,
    request_delay: float = 1.1,
) -> pd.DataFrame:
    """
    Pull company-news headlines from Finnhub for each ticker.

    Free tier limit: 60 requests/minute.
    request_delay (default 1.1 s) keeps us safely under that ceiling.

    Saves to: data/news_headlines.csv
    Returns: DataFrame with columns [headline, summary, ticker,
                                      timestamp, source, url]
    """
    tickers = tickers or TICKERS
    api_key = os.environ["FINNHUB_API_KEY"]

    end_dt = datetime.utcnow()
    start_dt = end_dt - timedelta(days=days_back)
    base_url = "https://finnhub.io/api/v1/company-news"

    records: list[dict] = []

    for ticker in tickers:
        print(f"  Fetching Finnhub news — {ticker} …", flush=True)
        params = {
            "symbol": ticker,
            "from": start_dt.strftime("%Y-%m-%d"),
            "to": end_dt.strftime("%Y-%m-%d"),
            "token": api_key,
        }
        try:
            resp = requests.get(base_url, params=params, timeout=15)
            resp.raise_for_status()
            for article in resp.json():
                ts_raw = article.get("datetime", 0)
                records.append({
                    "headline": article.get("headline", ""),
                    "summary": article.get("summary", ""),
                    "ticker": ticker,
                    "timestamp": datetime.utcfromtimestamp(ts_raw) if ts_raw else pd.NaT,
                    "source": article.get("source", ""),
                    "url": article.get("url", ""),
                })
        except Exception as exc:
            print(f"  Warning: Finnhub / {ticker} — {exc}")

        time.sleep(request_delay)   # respect free-tier rate limit

    df = pd.DataFrame(records)
    if df.empty:
        print("No news articles found — check FINNHUB_API_KEY.")
        return df

    df = df.sort_values("timestamp").reset_index(drop=True)

    out_path = "data/news_headlines.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} headlines → {out_path}")
    return df


# ---------------------------------------------------------------------------
# C: Price data via yfinance (no API key)
# ---------------------------------------------------------------------------

def load_price_data(
    tickers: list[str] | None = None,
    days_back: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download daily adjusted close prices and compute simple daily returns.

    Saves to: data/price_data.csv
    Returns: (close_df, returns_df) — both indexed by date, columns = tickers.
    """
    tickers = tickers or TICKERS
    end = datetime.today()
    start = end - timedelta(days=days_back)

    print(f"Downloading price data for {len(tickers)} tickers …", flush=True)
    raw = yf.download(
        tickers,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )

    # yfinance returns MultiIndex columns when multiple tickers are passed
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        # Single ticker: flat column named "Close"
        close = raw[["Close"]].copy()
        close.columns = tickers

    close.index.name = "date"

    returns = close.pct_change()
    returns.columns = [f"{t}_return" for t in returns.columns]

    out = pd.concat([close, returns], axis=1)
    out_path = "data/price_data.csv"
    out.to_csv(out_path)
    print(f"Saved price data ({len(close)} trading days) → {out_path}")
    return close, returns


# ---------------------------------------------------------------------------
# Quick smoke-test (price only — no API keys needed)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Price data smoke-test (no API keys required) ===")
    close, returns = load_price_data(days_back=10)
    print(close.tail(3))
