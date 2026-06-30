# Sentiment Alpha Signal: FinBERT vs Dictionary Methods on Financial News

## Overview

I wanted to know whether a transformer-based sentiment model extracts meaningfully different information from financial news headlines than a traditional finance-specific dictionary method, and whether either signal predicts short-term equity returns. The main finding is an ambiguous one: FinBERT produces a statistically significant negative correlation with next-day returns that survives Bonferroni correction, but the placebo test cannot rule out that the correlation reflects reactive news coverage of yesterday's price action rather than genuine predictive power. That ambiguity is the most useful result a 30-day pilot study can produce, because it defines exactly what a longer study with intraday timestamps would need to test.

## What Changed From the Original Plan

The project was initially designed to compare Reddit social sentiment against financial news headlines, using PRAW to pull posts from r/wallstreetbets, r/stocks, and r/investing alongside Finnhub headlines. During development, Reddit restricted its API access to moderation use cases only, which removed PRAW as a viable data source entirely. The project pivoted to a narrower but cleaner comparison: FinBERT against a Loughran-McDonald dictionary method, both applied to Finnhub company news headlines alone. Dropping Reddit arguably improved the study design, because scraped Reddit posts mix retail speculation with legitimate analysis in a way that is difficult to control for.

## Methodology

**Data.** Finnhub's free API returns up to 250 headlines per ticker per 30-day call. That ceiling produced 3,164 headlines across all 15 tickers over a 30-day window (June 1 to June 30, 2026). Coverage was uneven: mega-cap tickers hit the 250-article ceiling (GOOGL, NVDA, AMZN, MSFT each returned 248-250), while lightly covered names returned far fewer (AMC: 22, RIVN: 57, GME: 123). Daily adjusted close prices were downloaded via yfinance.

**Ticker selection.** The 15 tickers split into two groups. The mega-caps (AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA, META, AMD, NFLX, JPM) have dense analyst coverage and institutional ownership. The meme stocks (GME, AMC, PLTR, COIN, RIVN) have elevated retail attention and are the names where sentiment signals in the literature tend to be stronger. Including both groups makes the study more interesting: if either method captures genuine retail-driven mispricing, it should show more clearly in the meme stock subset.

**Loughran-McDonald dictionary scoring.** Each headline is tokenized and scored as (positive word count minus negative word count) divided by total word count. The LM lists are finance-domain-specific, which matters: words like "liability", "risk", and "debt" that general sentiment classifiers score as negative are neutral in the LM framework. The score per ticker per day is the mean across all headlines published on that date.

**FinBERT scoring.** FinBERT is a BERT-base model fine-tuned on the Financial PhraseBank dataset of roughly 10,000 labeled financial sentences. It classifies text as positive, negative, or neutral. The score used here is P(positive) minus P(negative), a value in (-1, 1). Headlines were scored in batches of 32 on CPU. The daily score is the mean of all headline scores for that ticker and date.

**Signal construction.** Sentiment was aggregated to one row per (ticker, date). Forward returns were computed over the trading-day index so weekends and holidays are skipped automatically: next-day return is close(t+1)/close(t) minus 1, and three-day return is close(t+3)/close(t) minus 1. The placebo falsification uses the past return: close(t)/close(t-1) minus 1. The final dataset has 177 ticker-day rows; valid return counts are lower because news published on weekends has no same-day closing price (100 valid 1-day pairs, 77 valid 3-day pairs).

## Results

LM showed no signal at any horizon. FinBERT showed one result that survives Bonferroni correction.

### Time-Series Correlation: sentiment(t) vs return(t+h), pooled across all tickers

| Method | Horizon | Pearson r | p | Spearman rho | p | n |
|---|---|---|---|---|---|---|
| LM | 1-day | -0.082 | 0.420 | -0.109 | 0.279 | 100 |
| LM | 3-day | -0.090 | 0.438 | -0.160 | 0.165 | 77 |
| FinBERT | 1-day | **-0.344** | **0.0005** | **-0.248** | **0.013** | 100 |
| FinBERT | 3-day | -0.012 | 0.918 | +0.021 | 0.858 | 77 |

### Cross-Sectional Sort: daily top-half vs bottom-half spread by sentiment rank

| Method | Horizon | Spread | Top half | Bottom half | t-stat | p | n days |
|---|---|---|---|---|---|---|---|
| LM | 1-day | +0.23% | +0.31% | +0.08% | 0.21 | 0.84 | 13 |
| LM | 3-day | +0.08% | -1.12% | -1.20% | 0.06 | 0.96 | 11 |
| FinBERT | 1-day | -1.40% | -0.37% | +1.03% | -1.70 | 0.11 | 13 |
| FinBERT | 3-day | +1.76% | +0.03% | -1.73% | 0.99 | 0.34 | 11 |

Eight tests were run in total (2 methods x 2 horizons x 2 test types). With Bonferroni correction the significance threshold drops from 0.05 to 0.00625. Only the FinBERT 1-day pooled correlation survives: raw p = 0.0005, corrected p = 0.004. The cross-sectional sort tests are all well clear of significance, but with only 13 sorting days that test has almost no statistical power regardless of what the data shows.

The negative sign on the FinBERT 1-day correlation is the first thing to explain: more positive sentiment predicts lower next-day returns. That is the opposite of what a naive bullish-news model would predict, and it is exactly the pattern the placebo test was designed to investigate.

## The Placebo Test: Why This Is the Real Finding

To test whether the FinBERT signal is predictive or reactive, I correlated the daily FinBERT score against the past return (yesterday's return) instead of the future return. If news reporters write positive coverage after stocks rally, and the rally then mean-reverts, the correlations with past and future returns would be opposite in sign and similar in magnitude. That is exactly what the test found.

| Target | Pearson r | p |
|---|---|---|
| FinBERT vs **future** return (next-day) | -0.344 | 0.0005 |
| FinBERT vs **past** return (previous day) | +0.251 | 0.012 |

Both correlations are statistically significant. The ratio of absolute magnitudes is 0.251 / 0.344 = 0.73, which sits in the ambiguous range where neither the reactive-coverage story nor the contrarian-signal story can be ruled out.

The reactive story goes like this: a stock rallies on day t (positive past return). Reporters cover the move with optimistic language, producing a high FinBERT score for that ticker on day t. The stock then pulls back on day t+1 as the move normalizes (negative future return). Under this reading, FinBERT is accurately capturing the tone of coverage that lags the price, and the negative correlation with future returns is a consequence of mean reversion, not sentiment causation.

The contrarian story goes like this: reporters correctly detect and amplify genuine investor optimism, but that optimism has already overpriced the stock, so the next day corrects. FinBERT is reading real sentiment that happens to have a predictive negative sign.

Both stories produce exactly the same numbers. Distinguishing them requires either intraday timestamp precision (to check whether the return move precedes or follows headline publication) or a much longer sample where market regimes vary. Neither is available with a 30-day free-tier dataset.

## Key Charts

`results/sentiment_signal_results.png` contains three panels.

Panel 1 is a scatter plot of daily FinBERT scores against next-day returns, with each ticker in a distinct color and a regression line overlaid. The negative slope is visible but the scatter is wide. The annotation shows the regression r and p value with a note indicating whether it clears the Bonferroni threshold. This panel makes it easy to see that the correlation is not driven by a few outlier tickers.

Panel 2 is a bar chart of Pearson r for all four method-horizon combinations. LM bars are blue, FinBERT bars are orange. Significance markers use the Bonferroni-corrected threshold for double stars and the uncorrected threshold for single stars. The FinBERT 1-day bar is the only one that clears either threshold. The FinBERT 3-day bar being effectively zero while the 1-day bar is -0.34 is the most suspicious feature of the dataset: genuine predictive signals typically decay gradually across horizons rather than disappearing at the next one.

Panel 3 shows the placebo test directly, with side-by-side bars for FinBERT versus future return and FinBERT versus past return. The opposite signs and similar magnitudes are immediately visible, and the panel includes the |r(past)| / |r(future)| ratio as a summary statistic.

## Limitations

**Short window.** 30 days is the Finnhub free tier ceiling. With roughly 20 trading days per ticker and 15 tickers pooled, n = 100 for the 1-day analysis. A true correlation of r = 0.10 has about 15% statistical power at that sample size. The FinBERT 1-day result (r = -0.34) is large enough to survive Bonferroni, but finding one significant result out of eight tests in a severely underpowered study is still a fragile basis for conclusions.

**Cross-sectional test is almost useless here.** Only 13 calendar days had enough tickers with valid returns to run the top-half vs bottom-half split. A t-test on 13 daily spreads has almost no power to detect economically meaningful effects. The sort analysis needs at minimum two to three months of data before it is worth interpreting.

**Multiple comparisons.** Eight hypothesis tests were run and Bonferroni was applied, which is the correct approach. One result survives. The corrected p-value (0.004) is below 0.05 but not dramatically so.

**Headlines only, no article body.** Finnhub's free tier returns headline text and a short summary. Full article body is not available. Sentiment classifiers perform better on longer text, and the LM scores in particular are often zero because short headlines contain no LM sentiment words at all.

**LM dictionary currency.** The Loughran-McDonald lists were designed for 10-K filings from the 2000s and 2010s. Crypto and fintech vocabulary (stablecoin, DeFi, tokenomics, HODL) does not appear in the original word lists. For tickers like COIN this is a real gap, and it likely suppresses LM scores for those names relative to FinBERT.

**Placebo test is ambiguous.** The reactive-coverage and genuine-contrarian interpretations produce identical correlations at daily resolution. Separating them requires intraday data or a longer sample, neither of which is available here.

## What I Would Do With More Time or Budget

A paid Finnhub tier or an alternative data vendor (Bloomberg, Refinitiv) unlocks 1 to 2 years of headline history per ticker. That is the minimum window needed to test whether the FinBERT result holds across different market regimes and is not an artifact of a single month.

An event-study design using precise headline timestamps matched against 5-minute intraday prices would cleanly separate reactive from predictive effects. If the return move precedes headline publication by 20 minutes, the coverage is reactive. If the return follows publication, there may be genuine price discovery in the sentiment signal.

Earnings call transcripts are a cleaner text source than wire headlines for this kind of comparison. The text is longer (better for both LM and FinBERT), the timing relative to the market open or close is precise, and the speaker is constrained to material financial information. Comparing model performance on transcripts versus headlines would distinguish whether the weak LM result here is a data-quality problem or a fundamental limitation of dictionary methods on this type of financial text.

## How to Run

```bash
# Setup
cd sentiment-alpha-signal
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Add Finnhub API key (free tier, requires email signup at finnhub.io)
cp .env.example .env
# Edit .env: set FINNHUB_API_KEY=your_key_here

# Pull data and run full pipeline
python src/pull_finnhub.py         # fetch headlines for all 15 tickers (~17 s)
python src/score_all.py            # score with LM and FinBERT (~3 min on CPU)
python src/signal_construction.py  # aggregate scores and attach returns
python src/analysis.py             # correlation, sort, Bonferroni, placebo
python src/plot.py                 # 3-panel results figure
```

## Project Structure

```
sentiment-alpha-signal/
+-- src/
|   +-- data_loader.py            # Finnhub and yfinance data functions
|   +-- pull_finnhub.py           # one-shot headline pull script
|   +-- score_all.py              # apply both scorers to headlines CSV
|   +-- sentiment_naive.py        # Loughran-McDonald dictionary scorer
|   +-- sentiment_finbert.py      # FinBERT scorer (ProsusAI/finbert)
|   +-- signal_construction.py    # aggregate scores and attach returns
|   +-- analysis.py               # correlation, sort, Bonferroni, placebo
|   +-- plot.py                   # 3-panel results figure
+-- data/
|   +-- news_headlines.csv
|   +-- sentiment_scores.csv
|   +-- signal_dataset.csv
+-- results/
|   +-- signal_analysis.csv
|   +-- sentiment_signal_results.png
+-- .env.example
+-- requirements.txt
```

## Tech Stack

Python 3, transformers, torch (FinBERT), pandas, NumPy, scipy, matplotlib, requests, yfinance, python-dotenv.
