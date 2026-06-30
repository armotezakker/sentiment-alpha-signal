"""
plot.py — three-panel diagnostic figure for the sentiment signal study.

Panel 1: FinBERT score vs next-day return scatter + regression, coloured by ticker
Panel 2: Pearson r bar chart (LM vs FinBERT, 1-day vs 3-day) with significance markers
Panel 3: Placebo test — future return vs past return correlation side by side

Saves: results/sentiment_signal_results.png
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from analysis import (
    run_time_series_correlation,
    run_cross_sectional_sort,
    run_bonferroni,
    run_placebo,
    N_TESTS,
)

BONF_THRESHOLD = 0.05 / N_TESTS   # 0.00625


def _regression_line(x, y):
    slope, intercept, r, p, _ = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 200)
    return x_line, slope * x_line + intercept, r, p


def plot_scatter(ax: plt.Axes, df: pd.DataFrame) -> None:
    valid = df[["ticker", "finbert_score", "next_day_return"]].dropna()
    tickers = sorted(valid["ticker"].unique())
    cmap    = plt.get_cmap("tab20", len(tickers))
    color_map = {t: cmap(i) for i, t in enumerate(tickers)}

    for ticker, grp in valid.groupby("ticker"):
        ax.scatter(
            grp["finbert_score"], grp["next_day_return"],
            color=color_map[ticker], label=ticker, s=30, alpha=0.75, zorder=3,
        )

    # Regression line
    x = valid["finbert_score"].values
    y = valid["next_day_return"].values
    x_line, y_line, r, p = _regression_line(x, y)
    ax.plot(x_line, y_line, color="black", linewidth=1.5, zorder=4)
    ax.axhline(0, color="grey", linewidth=0.6, linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.6, linestyle="--")

    sig_str = f"r = {r:.3f},  p = {p:.4f}"
    if p < BONF_THRESHOLD:
        sig_str += "  ** (Bonf.)"
    elif p < 0.05:
        sig_str += "  * (uncorr.)"
    ax.text(
        0.04, 0.96, sig_str,
        transform=ax.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("FinBERT score  (positive - negative prob)", fontsize=9)
    ax.set_ylabel("Next-day return", fontsize=9)
    ax.set_title("Panel 1 — FinBERT Score vs Next-Day Return", fontsize=10, fontweight="bold")
    ax.legend(
        loc="lower right", fontsize=6.5, ncol=2,
        framealpha=0.7, markerscale=1.2,
    )


def plot_correlation_bars(
    ax: plt.Axes,
    corr_df: pd.DataFrame,
    bonf_df: pd.DataFrame,
) -> None:
    labels   = ["LM\n1-day", "LM\n3-day", "FinBERT\n1-day", "FinBERT\n3-day"]
    colors   = ["#4C72B0", "#4C72B0", "#DD8452", "#DD8452"]
    r_vals   = corr_df["pearson_r"].tolist()
    p_vals   = corr_df["pearson_p"].tolist()
    corr_ps  = bonf_df[bonf_df["test"].str.contains("corr")]["corrected_p"].tolist()

    x = np.arange(len(labels))
    bars = ax.bar(x, r_vals, color=colors, width=0.55, zorder=3, edgecolor="white")

    # Significance markers above each bar
    for i, (r, p_raw, p_corr) in enumerate(zip(r_vals, p_vals, corr_ps)):
        y_pos = r + (0.01 if r >= 0 else -0.03)
        if p_corr < 0.05:
            marker = "**"
        elif p_raw < 0.05:
            marker = "*"
        else:
            marker = "ns"
        ax.text(
            i, y_pos + (0.005 if r >= 0 else -0.005),
            marker, ha="center", va="bottom" if r >= 0 else "top", fontsize=10,
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Pearson r", fontsize=9)
    ax.set_title("Panel 2 — Pooled Correlation by Method & Horizon", fontsize=10, fontweight="bold")
    ax.set_ylim(min(r_vals) - 0.12, max(r_vals) + 0.10)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)

    # Legend for significance
    legend_text = "** Bonferroni p<0.05   * uncorrected p<0.05   ns not significant"
    ax.text(
        0.5, -0.18, legend_text,
        transform=ax.transAxes, ha="center", fontsize=7.5, style="italic",
    )

    lm_patch  = mpatches.Patch(color="#4C72B0", label="LM dictionary")
    fb_patch  = mpatches.Patch(color="#DD8452", label="FinBERT")
    ax.legend(handles=[lm_patch, fb_patch], fontsize=8, loc="upper right")


def plot_placebo(ax: plt.Axes, placebo: dict) -> None:
    labels = ["Future return\n(next_day_return)", "Past return\n(prev_day_return)"]
    r_vals = [placebo["r_next"], placebo["r_prev"]]
    p_vals = [placebo["p_next"], placebo["p_prev"]]
    colors = ["#2ca02c" if placebo["r_next"] < 0 else "#d62728", "#e377c2"]

    x    = np.arange(2)
    bars = ax.bar(x, r_vals, color=colors, width=0.45, zorder=3, edgecolor="white")

    for i, (r, p) in enumerate(zip(r_vals, p_vals)):
        y_off = 0.008 if r >= 0 else -0.012
        star  = "* p<0.05" if p < 0.05 else f"p={p:.3f}"
        ax.text(
            i, r + y_off,
            f"r = {r:.3f}\n{star}",
            ha="center", va="bottom" if r >= 0 else "top",
            fontsize=9, fontweight="bold",
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Pearson r  (FinBERT score vs return)", fontsize=9)
    ax.set_title(
        "Panel 3 — Placebo Test: Is FinBERT Predicting or Reacting?",
        fontsize=10, fontweight="bold",
    )
    ax.set_ylim(
        min(r_vals) - 0.15,
        max(r_vals) + 0.15,
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)

    abs_next = abs(placebo["r_next"])
    abs_prev = abs(placebo["r_prev"])
    ratio    = abs_prev / abs_next if abs_next > 0 else float("inf")
    if ratio > 1.5:
        verdict = f"Reactive: |r(past)| / |r(future)| = {ratio:.1f}x"
    elif ratio < 0.67:
        verdict = f"Possibly predictive: |r(past)| / |r(future)| = {ratio:.1f}x"
    else:
        verdict = f"Ambiguous: |r(past)| / |r(future)| = {ratio:.1f}x"
    ax.text(
        0.5, 0.03, verdict,
        transform=ax.transAxes, ha="center", fontsize=8.5, style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9),
    )


def make_figure(
    signal_csv: str = "data/signal_dataset.csv",
    output_dir: str = "results",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(signal_csv, parse_dates=["date"])

    corr_df  = run_time_series_correlation(df)
    cross_df = run_cross_sectional_sort(df)
    bonf_df  = run_bonferroni(corr_df, cross_df)
    placebo  = run_placebo(df)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(
        "Sentiment Alpha Signal — 30-Day Pilot Study  "
        "(exploratory only, n ≈ 100 ticker-days)",
        fontsize=11, fontweight="bold", y=1.01,
    )

    plot_scatter(axes[0], df)
    plot_correlation_bars(axes[1], corr_df, bonf_df)
    plot_placebo(axes[2], placebo)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "sentiment_signal_results.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved → {out_path}")


if __name__ == "__main__":
    make_figure()
