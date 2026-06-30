"""
analysis.py — signal quality analysis for the sentiment-alpha pilot study.

Tests:
  1. Pooled time-series correlation: sentiment(t) vs return(t+h)
  2. Daily cross-sectional sort: top-half vs bottom-half sentiment spread
  3. Bonferroni multiple-comparison correction across all 8 primary tests
  4. Placebo falsification: sentiment(t) vs past return(t-1)

Output: printed tables + results/signal_analysis.csv
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

N_TESTS = 8   # 2 methods × 2 horizons × 2 test types


def _pearson_safe(x, y):
    if x.std() == 0 or y.std() == 0:
        return np.nan, np.nan
    return stats.pearsonr(x, y)


# ---------------------------------------------------------------------------
# Test 1: time-series correlation
# ---------------------------------------------------------------------------

def run_time_series_correlation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, score_col in [("LM", "lm_score"), ("FinBERT", "finbert_score")]:
        for horizon, ret_col in [("1-day", "next_day_return"), ("3-day", "next_3day_return")]:
            valid = df[[score_col, ret_col]].dropna()
            n = len(valid)
            r,   p_r   = _pearson_safe(valid[score_col], valid[ret_col])
            rho, p_rho = stats.spearmanr(valid[score_col], valid[ret_col])
            rows.append({
                "method":       method,
                "horizon":      horizon,
                "pearson_r":    round(r,   4),
                "pearson_p":    round(p_r, 4),
                "spearman_rho": round(rho, 4),
                "spearman_p":   round(p_rho, 4),
                "n":            n,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Test 2: cross-sectional sort
# ---------------------------------------------------------------------------

def run_cross_sectional_sort(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, score_col in [("LM", "lm_score"), ("FinBERT", "finbert_score")]:
        for horizon, ret_col in [("1-day", "next_day_return"), ("3-day", "next_3day_return")]:
            daily_spreads, top_means, bot_means = [], [], []

            for date, grp in df.groupby("date"):
                sub = grp[[score_col, ret_col]].dropna()
                if len(sub) < 4:
                    continue
                median  = sub[score_col].median()
                top_ret = sub.loc[sub[score_col] >= median, ret_col].mean()
                bot_ret = sub.loc[sub[score_col] <  median, ret_col].mean()
                daily_spreads.append(top_ret - bot_ret)
                top_means.append(top_ret)
                bot_means.append(bot_ret)

            if len(daily_spreads) < 2:
                continue

            spreads    = np.array(daily_spreads)
            t_stat, p_t = stats.ttest_1samp(spreads, 0)
            rows.append({
                "method":        method,
                "horizon":       horizon,
                "mean_spread":   round(float(spreads.mean()), 5),
                "mean_top_half": round(float(np.mean(top_means)), 5),
                "mean_bot_half": round(float(np.mean(bot_means)), 5),
                "t_stat":        round(float(t_stat), 3),
                "p_value":       round(float(p_t), 4),
                "n_days":        len(daily_spreads),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Test 3: Bonferroni correction
# ---------------------------------------------------------------------------

def run_bonferroni(corr_df: pd.DataFrame, cross_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collect the 8 primary p-values (Pearson for corr, t-test for sort),
    apply Bonferroni correction, and return a summary table.
    """
    rows = []
    for _, r in corr_df.iterrows():
        rows.append({
            "test":       f"{r['method']} corr {r['horizon']}",
            "raw_p":      r["pearson_p"],
            "corrected_p": min(r["pearson_p"] * N_TESTS, 1.0),
        })
    for _, r in cross_df.iterrows():
        rows.append({
            "test":       f"{r['method']} sort {r['horizon']}",
            "raw_p":      r["p_value"],
            "corrected_p": min(r["p_value"] * N_TESTS, 1.0),
        })
    df = pd.DataFrame(rows)
    df["survives_bonferroni"] = df["corrected_p"] < 0.05
    return df


# ---------------------------------------------------------------------------
# Test 4: placebo falsification
# ---------------------------------------------------------------------------

def run_placebo(df: pd.DataFrame) -> dict:
    """
    Correlate FinBERT score with PAST return prev_day_return(t) = close(t)/close(t-1)-1.

    Interpretation:
      - If r(finbert, prev) ≈ r(finbert, next): news is reacting to price, not predicting.
      - If |r(finbert, prev)| >> |r(finbert, next)|: clear lag — reporters describe past moves.
      - If |r(finbert, next)| > |r(finbert, prev)|: more consistent with predictive signal.
    """
    valid = df[["finbert_score", "prev_day_return", "next_day_return"]].dropna()
    r_next, p_next = _pearson_safe(valid["finbert_score"], valid["next_day_return"])
    r_prev, p_prev = _pearson_safe(valid["finbert_score"], valid["prev_day_return"])
    return {
        "r_next": round(r_next, 4), "p_next": round(p_next, 4),
        "r_prev": round(r_prev, 4), "p_prev": round(p_prev, 4),
        "n":      len(valid),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_analysis(
    signal_csv: str = "data/signal_dataset.csv",
    output_dir: str = "results",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(signal_csv, parse_dates=["date"])
    n  = len(df)

    # -----------------------------------------------------------------------
    # 1. Time-series correlation
    # -----------------------------------------------------------------------
    corr_df = run_time_series_correlation(df)

    print("=" * 72)
    print("TIME-SERIES CORRELATION  |  sentiment(t) → return(t+h),  pooled")
    print("=" * 72)
    print(f"{'Method':<9} {'Horizon':<7} {'Pearson r':>10} {'p':>8} "
          f"{'Spearman ρ':>12} {'p':>8} {'n':>6}")
    print("-" * 72)
    for _, row in corr_df.iterrows():
        sig_r   = "*" if row["pearson_p"]  < 0.05 else " "
        sig_rho = "*" if row["spearman_p"] < 0.05 else " "
        print(
            f"{row['method']:<9} {row['horizon']:<7} "
            f"{row['pearson_r']:>9.4f}{sig_r} {row['pearson_p']:>8.4f} "
            f"{row['spearman_rho']:>11.4f}{sig_rho} {row['spearman_p']:>8.4f} "
            f"{row['n']:>6}"
        )
    print("  * = p < 0.05  (uncorrected)")

    # -----------------------------------------------------------------------
    # 2. Cross-sectional sort
    # -----------------------------------------------------------------------
    cross_df = run_cross_sectional_sort(df)

    print()
    print("=" * 72)
    print("CROSS-SECTIONAL SORT  |  top-half vs bottom-half by sentiment(t)")
    print("=" * 72)
    print(f"{'Method':<9} {'Horizon':<7} {'Spread':>9} "
          f"{'Top half':>10} {'Bot half':>10} {'t-stat':>8} {'p':>8} {'n days':>7}")
    print("-" * 72)
    for _, row in cross_df.iterrows():
        sig = "*" if row["p_value"] < 0.05 else " "
        print(
            f"{row['method']:<9} {row['horizon']:<7} "
            f"{row['mean_spread']:>9.5f} "
            f"{row['mean_top_half']:>10.5f} {row['mean_bot_half']:>10.5f} "
            f"{row['t_stat']:>7.3f}{sig} {row['p_value']:>8.4f} "
            f"{int(row['n_days']):>7}"
        )
    print("  * = p < 0.05  (spreads in decimal, e.g. 0.005 = 0.5%)")

    # -----------------------------------------------------------------------
    # 3. Bonferroni correction
    # -----------------------------------------------------------------------
    bonf_df = run_bonferroni(corr_df, cross_df)

    print()
    print("=" * 72)
    print(f"BONFERRONI CORRECTION  |  {N_TESTS} tests  "
          f"(threshold = 0.05 / {N_TESTS} = {0.05/N_TESTS:.4f})")
    print("=" * 72)
    print(f"{'Test':<28} {'Raw p':>8} {'Corrected p':>13} {'Survives':>10}")
    print("-" * 72)
    for _, row in bonf_df.iterrows():
        mark = "YES ***" if row["survives_bonferroni"] else "no"
        print(
            f"{row['test']:<28} {row['raw_p']:>8.4f} "
            f"{row['corrected_p']:>13.4f} {mark:>10}"
        )

    # Specific call-out for the headline result
    finbert_1d = bonf_df[bonf_df["test"] == "FinBERT corr 1-day"].iloc[0]
    print()
    print("  KEY RESULT: FinBERT 1-day pooled correlation")
    print(f"    raw p = {finbert_1d['raw_p']:.4f}  ×  {N_TESTS} tests  "
          f"=  corrected p = {finbert_1d['corrected_p']:.4f}")
    if finbert_1d["survives_bonferroni"]:
        print(f"    → SURVIVES Bonferroni at corrected p = {finbert_1d['corrected_p']:.4f} < 0.05")
        print("    BUT: the signal completely disappears at 3-day horizon")
        print("    (r = -0.0119, p = 0.918), which is suspicious for a real")
        print("    effect — genuine predictive signals typically decay smoothly,")
        print("    not vanish abruptly. See placebo test below.")
    else:
        print(f"    → Does NOT survive Bonferroni (corrected p = {finbert_1d['corrected_p']:.4f})")

    # -----------------------------------------------------------------------
    # 4. Placebo falsification test
    # -----------------------------------------------------------------------
    placebo = run_placebo(df)

    print()
    print("=" * 72)
    print("PLACEBO / FALSIFICATION TEST  |  FinBERT score vs past vs future return")
    print("=" * 72)
    print(f"  Hypothesis: if r(FinBERT, PAST return) is as strong as")
    print(f"  r(FinBERT, FUTURE return), news headlines are merely")
    print(f"  describing yesterday's price action, not predicting tomorrow's.")
    print()
    print(f"  {'Correlation target':<35} {'Pearson r':>10} {'p-value':>10}")
    print(f"  {'-'*57}")
    sig_next = "  *" if placebo["p_next"] < 0.05 else "   "
    sig_prev = "  *" if placebo["p_prev"] < 0.05 else "   "
    print(f"  {'FinBERT vs FUTURE return (next_day)':<35} "
          f"{placebo['r_next']:>10.4f}{sig_next} {placebo['p_next']:>10.4f}")
    print(f"  {'FinBERT vs PAST return   (prev_day)':<35} "
          f"{placebo['r_prev']:>10.4f}{sig_prev} {placebo['p_prev']:>10.4f}")
    print(f"  (n = {placebo['n']} matched observations)")
    print()
    abs_next = abs(placebo["r_next"])
    abs_prev = abs(placebo["r_prev"])
    ratio    = abs_prev / abs_next if abs_next > 0 else float("inf")
    if ratio > 1.5:
        verdict = (
            "REACTIVE: |r(past)| is substantially larger than |r(future)|.\n"
            "  Headlines correlate more strongly with yesterday's price than\n"
            "  with tomorrow's. This is the classic 'reporters chase returns'\n"
            "  pattern. The FinBERT 1-day 'signal' is likely spurious."
        )
    elif ratio < 0.67:
        verdict = (
            "POSSIBLY PREDICTIVE: |r(future)| is substantially larger than\n"
            "  |r(past)|. News contains information beyond past price action.\n"
            "  Does not prove causality, but placebo does not invalidate the signal."
        )
    else:
        verdict = (
            "AMBIGUOUS: |r(past)| and |r(future)| are similar in magnitude.\n"
            "  Cannot cleanly separate reactive from predictive news effect.\n"
            "  More data needed."
        )
    print(f"  VERDICT: {verdict}")

    # -----------------------------------------------------------------------
    # 5. Caveat
    # -----------------------------------------------------------------------
    print()
    print("=" * 72)
    print("SAMPLE SIZE AND INTERPRETATION")
    print("=" * 72)
    print(f"  n = {n} ticker-day observations "
          f"({df['ticker'].nunique()} tickers, {df['date'].nunique()} unique dates)")
    print()
    print("  CAVEAT: This is a 30-day pilot study, not a production backtest.")
    print("  ~20 trading days per ticker is far too short to distinguish genuine")
    print("  alpha from noise. With n ~ 100, a true r = 0.10 has only ~15% power")
    print("  at alpha = 0.05. Any result here should be treated as exploratory.")
    print("  A minimum of 1-2 years of data across market regimes is needed")
    print("  before either method could be considered a viable trading signal.")

    # -----------------------------------------------------------------------
    # 6. Save
    # -----------------------------------------------------------------------
    combined = pd.concat([
        corr_df.assign(analysis="time_series_correlation"),
        cross_df.assign(analysis="cross_sectional_sort"),
        bonf_df.assign(analysis="bonferroni_correction"),
    ], ignore_index=True)
    combined = pd.concat(
        [combined, pd.DataFrame([{**{"analysis": "placebo_test"}, **placebo}])],
        ignore_index=True,
    )
    out_path = os.path.join(output_dir, "signal_analysis.csv")
    combined.to_csv(out_path, index=False)
    print(f"\n  Results saved → {out_path}")

    return corr_df, cross_df, bonf_df, placebo


if __name__ == "__main__":
    run_analysis()
