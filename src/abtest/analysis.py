"""
End-to-end experiment analysis on a per-user DataFrame.

Expected columns (only `group` and `converted` are required):
    group             'control' / 'treatment'  (or 'A' / 'B')
    converted         0/1 primary metric
    added_to_cart     0/1 secondary metric          (optional)
    revenue           revenue per user, 0 if none    (optional)
    pre_period_spend  pre-experiment covariate       (optional, enables CUPED)
    page_load_ms      guardrail, lower is better     (optional)
    bounced           guardrail, lower is better     (optional)
    timestamp         assignment time                (optional, enables daily view)
    device / traffic_source / user_type / country    (optional segments)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .bayes import beta_binomial_ab
from .power import mde_for_sample_size
from .stats import (
    benjamini_hochberg,
    cuped_ttest,
    holm_correction,
    obrien_fleming_boundary,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
)

GROUP_ALIASES = {"a": "control", "control": "control", "b": "treatment", "treatment": "treatment",
                 "variant": "treatment", "test": "treatment"}
SEGMENT_COLUMNS = ["device", "traffic_source", "user_type", "country"]


@dataclass
class ExperimentConfig:
    name: str = "Product page redesign"
    alpha: float = 0.05
    expected_ratio: float = 0.5
    primary_metric: str = "converted"
    # Guardrails: metric -> max tolerated RELATIVE increase (they are "lower is better")
    guardrails: dict = field(default_factory=lambda: {"page_load_ms": 0.05, "bounced": 0.02})
    planned_days: Optional[int] = 21
    min_practical_lift: float = 0.01  # smallest relative lift worth shipping


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise group labels, drop users seen in both groups, parse timestamps."""
    if "group" not in df.columns or "converted" not in df.columns:
        raise ValueError("Data needs at least 'group' and 'converted' columns")
    out = df.copy()
    out["group"] = out["group"].astype(str).str.strip().str.lower().map(GROUP_ALIASES)
    out = out.dropna(subset=["group"])
    if "user_id" in out.columns:
        multi = out.groupby("user_id")["group"].nunique()
        out = out[~out["user_id"].isin(multi[multi > 1].index)]
        out = out.drop_duplicates("user_id", keep="first")
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["converted"] = out["converted"].astype(int)
    if set(out["group"].unique()) != {"control", "treatment"}:
        raise ValueError("Data must contain both a control and a treatment group")
    return out


def _prop(df: pd.DataFrame, col: str, alpha: float) -> dict:
    g = df.groupby("group")[col].agg(["sum", "count"])
    return two_proportion_ztest(int(g.loc["control", "sum"]), int(g.loc["control", "count"]),
                                int(g.loc["treatment", "sum"]), int(g.loc["treatment", "count"]), alpha)


def _split(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    return (df.loc[df.group == "control", col].to_numpy(float), df.loc[df.group == "treatment", col].to_numpy(float))


def segment_analysis(df: pd.DataFrame, segment: str, metric: str = "converted", alpha: float = 0.05) -> list[dict]:
    rows = []
    for value, sub in df.groupby(segment):
        if sub["group"].nunique() < 2:
            continue
        res = _prop(sub, metric, alpha)
        rows.append({"segment": segment, "value": str(value), "users": int(len(sub)), **res})
    if rows:
        holm = holm_correction([r["p_value"] for r in rows])
        bh = benjamini_hochberg([r["p_value"] for r in rows])
        for r, h, b in zip(rows, holm, bh):
            r["p_holm"], r["p_bh"] = h, b
            r["significant_holm"] = bool(h < alpha)
    return rows


def daily_cumulative(df: pd.DataFrame, metric: str = "converted", alpha: float = 0.05,
                     planned_days: Optional[int] = None) -> list[dict]:
    """Cumulative result after each day - shows how results move and why peeking is dangerous."""
    d = df.dropna(subset=["timestamp"]).copy()
    d["date"] = d["timestamp"].dt.date
    daily = d.groupby(["date", "group"])[metric].agg(["sum", "count"]).unstack("group").fillna(0).cumsum()
    total_days = planned_days or len(daily)
    out = []
    for i, (date, row) in enumerate(daily.iterrows(), start=1):
        x_c, n_c = row[("sum", "control")], row[("count", "control")]
        x_t, n_t = row[("sum", "treatment")], row[("count", "treatment")]
        if min(n_c, n_t) == 0:
            continue
        r = two_proportion_ztest(int(x_c), int(n_c), int(x_t), int(n_t), alpha)
        frac = min(1.0, i / total_days)
        out.append({
            "date": str(date), "day": i, "n_control": int(n_c), "n_treatment": int(n_t),
            "control_rate": r["control_rate"], "treatment_rate": r["treatment_rate"],
            "rel_lift": r["rel_lift"], "rel_ci_low": r["rel_ci_low"], "rel_ci_high": r["rel_ci_high"],
            "z_stat": r["z_stat"], "p_value": r["p_value"],
            "obf_boundary": obrien_fleming_boundary(frac, alpha),
        })
    return out


def decide(primary: dict, guardrails: dict, srm: dict, cfg: ExperimentConfig) -> dict:
    """Turn statistics into a ship / don't ship recommendation with reasons."""
    reasons = []
    if srm["srm_detected"]:
        return {"decision": "INVALID - INVESTIGATE",
                "reasons": [f"Sample ratio mismatch (p = {srm['p_value']:.2e}). Fix assignment before reading results."]}

    breached = [k for k, g in guardrails.items() if g["breached"]]
    if breached:
        reasons.append("Guardrail(s) breached: " + ", ".join(breached))

    lift, lo = primary["rel_lift"], primary["rel_ci_low"]
    if primary["significant"] and lift > 0:
        reasons.append(f"Primary metric up {lift:+.2%} (95% CI {lo:+.2%} to {primary['rel_ci_high']:+.2%}), "
                       f"p = {primary['p_value']:.4f}")
        if lo < cfg.min_practical_lift:
            reasons.append(f"Lower CI bound is below the {cfg.min_practical_lift:.0%} practical threshold - "
                           "the true gain could be small.")
        decision = "DON'T SHIP" if breached else "SHIP"
    elif primary["significant"] and lift < 0:
        reasons.append(f"Primary metric DOWN {lift:+.2%}, p = {primary['p_value']:.4f}")
        decision = "DON'T SHIP"
    else:
        reasons.append(f"No significant change in primary metric (p = {primary['p_value']:.3f}).")
        decision = "INCONCLUSIVE"
    return {"decision": decision, "reasons": reasons}


def run_full_analysis(df: pd.DataFrame, cfg: Optional[ExperimentConfig] = None, include_daily: bool = True) -> dict:
    cfg = cfg or ExperimentConfig()
    df = clean(df)
    a = cfg.alpha
    n_c, n_t = int((df.group == "control").sum()), int((df.group == "treatment").sum())

    report: dict = {"experiment": cfg.name, "config": asdict(cfg), "n_users": int(len(df))}
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        report["start"] = str(df["timestamp"].min().date())
        report["end"] = str(df["timestamp"].max().date())
        report["days"] = int(df["timestamp"].dt.date.nunique())

    report["srm"] = srm_check(n_c, n_t, cfg.expected_ratio)

    primary = _prop(df, cfg.primary_metric, a)
    report["primary"] = {"metric": cfg.primary_metric, **primary}
    report["bayesian"] = beta_binomial_ab(int(primary["control_rate"] * n_c + 0.5), n_c,
                                          int(primary["treatment_rate"] * n_t + 0.5), n_t)
    mde = mde_for_sample_size(primary["control_rate"], min(n_c, n_t), a)
    # Design check: smallest lift this test could reliably detect (80% power).
    # (We deliberately do NOT report "observed power" - it is just a restatement of the p-value.)
    report["power"] = mde

    secondary = {}
    if "added_to_cart" in df.columns:
        secondary["added_to_cart"] = _prop(df, "added_to_cart", a)
    if "revenue" in df.columns:
        c, t = _split(df, "revenue")
        secondary["revenue_per_user"] = welch_ttest(c, t, a)
        buyers = df[df[cfg.primary_metric] == 1]
        if buyers.group.nunique() == 2:
            bc, bt = _split(buyers, "revenue")
            secondary["avg_order_value"] = welch_ttest(bc, bt, a)
        if "pre_period_spend" in df.columns:
            xc, xt = _split(df, "pre_period_spend")
            report["cuped"] = cuped_ttest(c, xc, t, xt, a)
    report["secondary"] = secondary

    guardrails = {}
    for metric, tol in cfg.guardrails.items():
        if metric not in df.columns:
            continue
        if set(df[metric].dropna().unique()) <= {0, 1}:
            res = _prop(df, metric, a)
        else:
            res = welch_ttest(*_split(df, metric), alpha=a)
        # breached if we are confident the metric got worse by more than the tolerance
        res["tolerance_rel"] = tol
        res["breached"] = bool(res["rel_ci_low"] > tol) or bool(res["significant"] and res["rel_lift"] > tol)
        guardrails[metric] = res
    report["guardrails"] = guardrails

    report["segments"] = {s: segment_analysis(df, s, cfg.primary_metric, a) for s in SEGMENT_COLUMNS if s in df.columns}
    if include_daily and "timestamp" in df.columns and df["timestamp"].notna().any():
        report["daily"] = daily_cumulative(df, cfg.primary_metric, a, cfg.planned_days)

    report["decision"] = decide(primary, guardrails, report["srm"], cfg)
    return report
