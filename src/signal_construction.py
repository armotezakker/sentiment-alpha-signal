"""
signal_construction.py — aggregate sentiment scores and attach forward returns.

Produces data/signal_dataset.csv:
  ticker, date, lm_score, finbert_score, headline_count,
  next_day_return, next_3day_return
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "TSLA", "META", "AMD",  "NFLX", "JPM",
    "GME",  "AMC",  "PLTR", "COIN", "RIVN",
]


def load_and_aggregate(
    sentiment_scores_csv: str = "data/sentiment_scores.csv",
) -> pd.DataFrame:
    """
    Group headline-level scores to one row per (ticker, date).
    Returns columns: ticker, date, lm_score, finbert_score, headline_count.
    """
    df = pd.read_csv(sentiment_scores_csv, parse_dates=["date"])
    df["date"] = df["date"].dt.date

    daily = (
        df.groupby(["ticker", "date"], as_index=False)
          .agg(
              lm_score=("lm_score",      "mean"),
              finbert_score=("finbert_score", "mean"),
              headline_count=("headline", "count"),
          )
    )
    print(f"Aggregated to {len(daily):,} ticker-day rows "
          f"({daily['ticker'].nunique()} tickers, {daily['date'].nunique()} dates)")
    return daily


def load_prices_with_forward_returns(
    tickers: list[str] | None = None,
    days_back: int = 90,
) -> pd.DataFrame:
    """
    Download daily adjusted close prices and compute forward returns in long format.

    next_day_return(t)  = close(t+1 trading day) / close(t) - 1
    next_3day_return(t) = close(t+3 trading days) / close(t) - 1

    The shift operates on the ordered trading-day index, so weekends and
    holidays are skipped automatically.

    Returns long DataFrame: ticker, date, next_day_return, next_3day_return.
    """
    tickers = tickers or TICKERS
    end   = datetime.today()
    start = end - timedelta(days=days_back)

    raw = yf.download(
        tickers,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )

    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(raw.columns, pd.MultiIndex):
        close.columns = tickers

    # Shift on trading-day axis — correct for non-consecutive calendar dates
    ret_prev = close.pct_change().rename(          # close(t)/close(t-1)-1
        columns=lambda t: f"{t}__rp"
    )
    ret1 = (close.shift(-1) / close - 1).rename(  # close(t+1)/close(t)-1
        columns=lambda t: f"{t}__r1"
    )
    ret3 = (close.shift(-3) / close - 1).rename(  # close(t+3)/close(t)-1
        columns=lambda t: f"{t}__r3"
    )

    # Melt to long format
    def melt_col(df_wide, suffix, col_name):
        df_wide = df_wide.copy()
        df_wide.index.name = "date"
        long = df_wide.reset_index().melt(
            id_vars="date", var_name="ticker", value_name=col_name
        )
        long["ticker"] = long["ticker"].str.replace(suffix, "", regex=False)
        return long

    rp_long = melt_col(ret_prev, "__rp", "prev_day_return")
    r1_long = melt_col(ret1,     "__r1", "next_day_return")
    r3_long = melt_col(ret3,     "__r3", "next_3day_return")

    price_df = rp_long.merge(r1_long, on=["date", "ticker"]) \
                      .merge(r3_long, on=["date", "ticker"])
    price_df["date"] = pd.to_datetime(price_df["date"]).dt.date
    return price_df


def build_signal_dataset(
    sentiment_csv: str = "data/sentiment_scores.csv",
    output_csv:    str = "data/signal_dataset.csv",
) -> pd.DataFrame:
    """
    Merge daily sentiment aggregates with forward price returns.
    Drops rows where either return is NaN (end-of-sample and non-trading days).
    """
    sentiment = load_and_aggregate(sentiment_csv)
    prices    = load_prices_with_forward_returns()

    # Left join from sentiment so every news day is represented;
    # NaN in return columns = weekend/holiday or beyond end-of-price-data.
    # analysis.py drops NaN per horizon so 1-day and 3-day get independent counts.
    merged = sentiment.merge(prices, on=["ticker", "date"], how="left")

    cols = [
        "ticker", "date", "lm_score", "finbert_score",
        "headline_count", "prev_day_return", "next_day_return", "next_3day_return",
    ]
    merged = merged[cols].sort_values(["ticker", "date"]).reset_index(drop=True)
    merged.to_csv(output_csv, index=False)

    n0 = merged["prev_day_return"].notna().sum()
    n1 = merged["next_day_return"].notna().sum()
    n3 = merged["next_3day_return"].notna().sum()
    print(f"\nSignal dataset saved → {output_csv}")
    print(f"  Total rows : {len(merged):,}  ({merged['ticker'].nunique()} tickers, "
          f"{merged['date'].nunique()} unique dates)")
    print(f"  Range      : {merged['date'].min()} to {merged['date'].max()}")
    print(f"  Valid prev-day returns : {n0}")
    print(f"  Valid 1-day returns    : {n1}  (NaN = non-trading days)")
    print(f"  Valid 3-day returns    : {n3}  (NaN incl. end-of-sample)")
    return merged


if __name__ == "__main__":
    build_signal_dataset()
