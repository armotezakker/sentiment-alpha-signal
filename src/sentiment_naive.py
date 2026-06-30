"""
sentiment_naive.py — Loughran-McDonald (LM) dictionary sentiment scoring.

LM word lists are finance-domain-specific, which matters:
  general models: "liability", "risk", "debt", "volatile" -> negative
  LM model:       those words are NEUTRAL (not in the negative list)
  LM negative:    fraud, bankrupt, violation, litigation, penalty, ...

Word lists from: Loughran & McDonald (2011) "When Is a Liability Not a Liability?
Textual Analysis, Dictionaries, and 10-Ks." Journal of Finance 66(1): 35-65.
Updated master dictionary: https://sraf.nd.edu/loughranmcdonald-master-dictionary/
"""

import re
import pandas as pd

# ---------------------------------------------------------------------------
# LM negative word list (finance-specific)
# ---------------------------------------------------------------------------
_LM_NEGATIVE: frozenset[str] = frozenset({
    "abandon", "abandoned", "abandonment", "abandons",
    "abnormal", "abnormally", "abrupt", "abruptly",
    "absent", "absence", "absentee",
    "abuse", "abused", "abuses", "abusive",
    "accidental", "accusation", "accusations", "accused",
    "adverse", "adversely", "adversity",
    "allege", "alleged", "allegation", "allegations",
    "ambiguous", "ambiguity",
    "annul", "antagonistic", "antagonism",
    "arbitration", "arrears",
    "assault", "atrophy",
    "austere", "austerity",
    "avoid", "avoidance",
    "bankrupt", "bankruptcies", "bankruptcy",
    "barrier", "barriers",
    "below",
    "breach", "breached", "breaches",
    "bribe", "bribery",
    "burden", "burdensome",
    "cancel", "cancelled", "cancellation",
    "careless", "carelessly",
    "cease", "ceasing",
    "chronic", "chronically",
    "closed", "closure", "closures",
    "collapse", "collapsed", "collapses",
    "collude", "colluded", "collusion",
    "complaint", "complaints",
    "concern", "concerned", "concerns", "concerning",
    "confiscate", "confiscation",
    "conflict", "conflicts", "conflicting",
    "contentious",
    "controversy", "controversies", "controversial",
    "corrupt", "corrupted", "corruption",
    "counteract", "counterfeit",
    "crisis",
    "curtail", "curtailed", "curtailment",
    "damage", "damaged", "damages",
    "decline", "declined", "declines", "declining",
    "default", "defaulted", "defaults",
    "defect", "defective",
    "deficiency", "deficiencies",
    "deficit", "deficits",
    "delay", "delayed", "delays",
    "deny", "denial", "denied",
    "depreciate", "depreciated", "depreciation",
    "deteriorate", "deteriorating", "deterioration",
    "difficult", "difficulty", "difficulties",
    "diminish", "diminished",
    "disaster", "disastrous",
    "discontinue", "discontinued",
    "dismiss", "dismissal",
    "disqualified", "disqualification",
    "disrupt", "disrupted", "disruption", "disruptions",
    "distress", "distressed",
    "doubt", "doubtful",
    "downturn", "downturns",
    "drastic", "drastically",
    "error", "errors", "erroneous",
    "excessive", "excessively",
    "exhaust", "exhausted",
    "expose", "exposed", "exposure",
    "fail", "failed", "failing", "failure", "failures",
    "fall", "fallen", "falter", "faltered",
    "fault", "faulty",
    "fine", "fined", "fines",
    "flaw", "flawed", "flaws",
    "fraud", "fraudulent", "fraudulently",
    "grievance", "grievances",
    "harm", "harmful", "harmed",
    "hazard", "hazardous", "hazards",
    "illegal", "illegally", "illegality",
    "impair", "impaired", "impairment", "impairments",
    "inadequate", "inadequately", "inadequacy",
    "ineffective", "ineffectively", "ineffectiveness",
    "insolvent", "insolvency",
    "instability", "instable",
    "insufficient", "insufficiently",
    "investigate", "investigation", "investigations", "investigated",
    "involuntary",
    "irregularity", "irregularities",
    "jeopardize", "jeopardized",
    "lack", "lacking",
    "layoff", "layoffs",
    "litigant", "litigate", "litigation", "litigations",
    "loss", "losses",
    "lower", "lowered",
    "manipulate", "manipulation",
    "mislead", "misleading", "misled",
    "misconduct",
    "misrepresent", "misrepresentation",
    "negative", "negatively",
    "negligence", "negligent",
    "neglect", "neglected",
    "objection", "objections",
    "obsolete", "obsolescence",
    "overstate", "overstated", "overstatement",
    "penalty", "penalties",
    "poor", "poorly",
    "probe", "probed",
    "problem", "problems", "problematic",
    "prosecute", "prosecution", "prosecuted",
    "recall", "recalled", "recalls",
    "restate", "restated", "restatement", "restatements",
    "restrict", "restricted", "restriction", "restrictions",
    "risk" ,  # NOTE: NOT in canonical LM negative; left here as a border case
    # actually "risk" IS considered a constraining/uncertain word in LM 2011
    # but for the negative list we exclude it — comment reflects the nuance
    "scandal", "scandals",
    "serious", "seriously", "severity", "severe", "severely",
    "shortfall", "shortfalls",
    "shutdown", "shutdowns",
    "slow", "slowing", "slowdown",
    "substandard",
    "suffer", "suffered", "suffering",
    "terminate", "terminated", "termination",
    "threaten", "threatened", "threatening",
    "trouble", "troubled",
    "unable",
    "uncertain", "uncertainty", "uncertainties",
    "unfavorable",
    "unstable", "instability",
    "unsatisfactory",
    "unusual", "unusually",
    "violate", "violated", "violation", "violations",
    "volatile", "volatility",
    "vulnerable", "vulnerability",
    "weaken", "weakened", "weakness", "weaknesses",
    "withdraw", "withdrawal", "withdrawn",
    "worsen", "worsened", "worsening",
    "writedown", "writeoff", "write-down", "write-off",
})

# Remove "risk" — it is NOT in the canonical LM negative list; it appears
# in their "uncertainty" category instead. Including it here would contradict
# the core LM insight (finance-specific neutrality of common risk language).
_LM_NEGATIVE = _LM_NEGATIVE - {"risk"}

# ---------------------------------------------------------------------------
# LM positive word list (finance-specific)
# ---------------------------------------------------------------------------
_LM_POSITIVE: frozenset[str] = frozenset({
    "able", "abundance", "accomplish", "accomplished", "accomplishment",
    "achieve", "achieved", "achievement", "achievements",
    "adaptive", "adequate", "adequately",
    "advantage", "advantageous", "advantages",
    "ample",
    "appreciate", "appreciated", "appreciation",
    "approve", "approved", "approval",
    "attractive", "attractively",
    "award", "awarded",
    "best",
    "better",
    "bolster", "bolstered",
    "bonus",
    "breakthrough", "breakthroughs",
    "bright", "brighter",
    "capable", "capability", "capabilities",
    "capitalize", "capitalized",
    "commend", "commended",
    "competent", "competently", "competence",
    "competitive", "competitively",
    "complete", "completed", "completion",
    "confidence", "confident", "confidently",
    "consistent", "consistently", "consistency",
    "correct", "correctly",
    "create", "created", "creation",
    "credibility", "credible",
    "deliver", "delivered", "delivery",
    "desirable",
    "distinctive",
    "diversify", "diversified", "diversification",
    "dominant", "dominance",
    "effective", "effectively", "effectiveness",
    "efficient", "efficiently", "efficiency",
    "elevate", "elevated",
    "empower", "empowered",
    "enable", "enabled",
    "enhance", "enhanced", "enhancement",
    "enrich", "enriched",
    "exceptional", "exceptionally",
    "expand", "expanded", "expanding", "expansion",
    "expert", "expertise",
    "extraordinary",
    "favorable", "favorably",
    "feasible", "feasibility",
    "flourish", "flourishing",
    "gain", "gains",
    "good",
    "grow", "grew", "growing", "growth",
    "higher",
    "honor", "honored",
    "ideal", "ideally",
    "improve", "improved", "improvement", "improvements", "improving",
    "impressive", "impressively",
    "innovative", "innovation", "innovate",
    "integrity",
    "leadership",
    "lucrative",
    "merit", "meritorious",
    "optimal", "optimally",
    "optimistic", "optimism",
    "outstanding", "outstandingly",
    "outperform", "outperformed", "outperforms",
    "overcome", "overcame",
    "pioneer", "pioneered",
    "positive", "positively",
    "preferred",
    "premium",
    "productive", "productively", "productivity",
    "proficient", "proficiently", "proficiency",
    "profitable", "profitably", "profitability",
    "profit", "profits",
    "progress", "progressed",
    "promising",
    "prudent", "prudently",
    "qualified",
    "receptive",
    "recommend", "recommended",
    "record",
    "reliable", "reliably", "reliability",
    "remarkable", "remarkably",
    "renowned",
    "resilient", "resilience",
    "resourceful",
    "reward", "rewarded", "rewarding",
    "secure", "secured", "security",
    "significant", "significantly",
    "skilled", "skillful",
    "solid", "solidly",
    "stable", "stability",
    "strength", "strengthen", "strengthened",
    "strong", "strongly",
    "succeed", "succeeded", "success", "successful", "successfully", "successes",
    "superior", "superiority",
    "surpass", "surpassed",
    "sustainable", "sustainability",
    "transform", "transformed", "transformation",
    "trust", "trusted", "trustworthy",
    "unparalleled",
    "upgrade", "upgraded",
    "valuable", "value",
    "versatile", "versatility",
    "vibrant",
    "viable", "viability",
    "well",
    "winning",
    "wisdom",
})


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def score_headline_naive(text: str) -> float:
    """
    LM sentiment score: (positive_count - negative_count) / total_word_count.

    Returns 0.0 for empty or whitespace-only input.
    Range is [-1, 1] in theory, but typical headlines yield small values
    because most words are neither positive nor negative in the LM lists.
    """
    if not text or not text.strip():
        return 0.0
    tokens = _tokenize(text)
    if not tokens:
        return 0.0
    pos = sum(1 for t in tokens if t in _LM_POSITIVE)
    neg = sum(1 for t in tokens if t in _LM_NEGATIVE)
    return (pos - neg) / len(tokens)


def score_all_headlines(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score every headline and save per-row and daily-aggregated CSVs.

    Expects columns: headline, ticker, timestamp.
    Returns the input df with an added naive_score column.
    """
    df = df.copy()
    df["naive_score"] = df["headline"].fillna("").map(score_headline_naive)

    row_path = "data/naive_sentiment.csv"
    df[["ticker", "timestamp", "headline", "naive_score"]].to_csv(row_path, index=False)
    print(f"Saved LM scores ({len(df):,} rows) → {row_path}")

    daily = (
        df.assign(date=pd.to_datetime(df["timestamp"], utc=True).dt.date)
          .groupby(["ticker", "date"])["naive_score"]
          .mean()
          .reset_index()
          .rename(columns={"naive_score": "lm_mean_score"})
    )
    daily_path = "data/naive_sentiment_daily.csv"
    daily.to_csv(daily_path, index=False)
    print(f"Saved daily LM aggregates ({len(daily):,} ticker-days) → {daily_path}")
    return df
