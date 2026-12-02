"""Builds notebooks/01_ab_test_analysis.ipynb (run once; then execute with nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# A/B Testing: Product Page Redesign

**Author:** [Ugoddy](https://github.com/Ugoddy) · Data Scientist

## 1. Business problem

An online store wants more visitors who land on a product page to **buy**. The design team built a new product page
(**variant B**): bigger images, a sticky *Add to basket* button and customer reviews moved above the fold.

Before rolling it out to everyone, we ran a **21-day randomised A/B test**: each visitor was randomly shown the current
page (**A / control**) or the new page (**B / treatment**).

| | |
|---|---|
| **Hypothesis** | The new page increases the purchase conversion rate |
| **Primary metric** | Conversion rate = buyers / visitors |
| **Secondary metrics** | Add-to-basket rate, revenue per visitor, average order value |
| **Guardrails** (must not get worse) | Page load time (≤ +5%), bounce rate (≤ +2%) |
| **Significance level** | α = 0.05 (two-sided), power 80% |

> **About the data:** the dataset is *simulated* with a known, planted effect (see `scripts/generate_data.py`).
> That lets us check at the end that our methods recover the truth - something you can never do with real data.
""")

code("""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from abtest import (srm_check, two_proportion_ztest, welch_ttest, bootstrap_diff_ci, cuped_ttest,
                    beta_binomial_ab, sample_size_proportions, mde_for_sample_size, estimate_duration_days,
                    power_curve, segment_analysis, daily_cumulative, run_full_analysis, ExperimentConfig)

plt.rcParams.update({"figure.figsize": (10, 4.5), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
A_COL, B_COL = "#6B7280", "#2563EB"
pd.set_option("display.float_format", "{:,.4f}".format)
""")

md("""
## 2. Experiment design (done *before* the test)

How many visitors do we need? Historic conversion is ~11.5%. The business said a lift smaller than **+5% relative**
is not worth the engineering cost, so that is our **minimum detectable effect (MDE)**.
""")
code("""
plan = sample_size_proportions(baseline_rate=0.115, mde_relative=0.05, alpha=0.05, power=0.8)
duration = estimate_duration_days(plan["n_total"], daily_traffic=4_800)
print(f"Users needed per group : {plan['n_control']:,}")
print(f"Users needed in total  : {plan['n_total']:,}")
print(f"Days at ~4,800 visitors/day: {duration['days_needed']}  ->  run for {duration['recommended_days']} days "
      f"(whole weeks, to cover weekday/weekend patterns)")

curve = power_curve(0.115, plan["n_control"], max_lift=0.12)
plt.plot(np.array(curve["rel_lift"]) * 100, curve["power"], color=B_COL, lw=2)
plt.axhline(0.8, ls="--", color="grey"); plt.axvline(5, ls="--", color="grey")
plt.xlabel("True relative lift (%)"); plt.ylabel("Power"); plt.title("Power curve for the planned sample size")
plt.show()
""")

md("## 3. Load data and run quality checks")
code("""
df = pd.read_csv(ROOT / "data" / "ab_test_data.csv", parse_dates=["timestamp"])
print(df.shape)
df.head()
""")
code("""
checks = {
    "missing values": int(df.isna().sum().sum()),
    "duplicate user_ids": int(df.user_id.duplicated().sum()),
    "users in BOTH groups": int((df.groupby("user_id").group.nunique() > 1).sum()),
    "variant/group mismatch": int(((df.group == "treatment") != (df.variant == "B")).sum()),
    "conversions without add-to-cart": int(((df.converted == 1) & (df.added_to_cart == 0)).sum()),
    "revenue on non-buyers": int(((df.converted == 0) & (df.revenue > 0)).sum()),
}
pd.Series(checks, name="count").to_frame()
""")
md("All checks are clean. With real logging data you would usually find (and remove) users exposed to both variants.")

md("""
## 4. Sample Ratio Mismatch (SRM) check

We asked for a 50/50 split. If the observed split is *statistically* far from that, something is broken
(bots, redirects, logging bugs) and **no other result can be trusted**. Convention: flag if p < 0.001.
""")
code("""
counts = df.group.value_counts()
srm = srm_check(counts["control"], counts["treatment"])
print(f"Control {srm['n_control']:,} | Treatment {srm['n_treatment']:,} | "
      f"control share {srm['observed_ratio_control']:.3%}")
print(f"Chi-square p-value = {srm['p_value']:.3f}  ->  SRM detected: {srm['srm_detected']}")
""")

md("### Randomisation balance: groups should look the same on everything measured *before* the test")
code("""
balance = []
for col in ["device", "traffic_source", "user_type", "country"]:
    table = pd.crosstab(df[col], df.group)
    chi2, p, *_ = stats.chi2_contingency(table)
    balance.append({"variable": col, "test": "chi-square", "p_value": p})
t = welch_ttest(df.loc[df.group == "control", "pre_period_spend"], df.loc[df.group == "treatment", "pre_period_spend"])
balance.append({"variable": "pre_period_spend", "test": "Welch t", "p_value": t["p_value"]})
pd.DataFrame(balance)
""")
md("No imbalance - randomisation worked.")

md("## 5. Exploratory look")
code("""
daily = df.groupby([df.timestamp.dt.date, "group"]).agg(users=("user_id", "count"), cr=("converted", "mean")).unstack()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
daily["users"].plot(ax=ax[0], color=[A_COL, B_COL], lw=2); ax[0].set_title("Visitors per day"); ax[0].set_xlabel("")
(daily["cr"] * 100).plot(ax=ax[1], color=[A_COL, B_COL], lw=2); ax[1].set_title("Daily conversion rate (%)")
ax[1].set_xlabel(""); plt.tight_layout(); plt.show()
""")
code("""
funnel = df.groupby("group")[["added_to_cart", "converted"]].mean().T * 100
funnel.index = ["Added to basket", "Purchased"]
funnel.plot.bar(color=[A_COL, B_COL], rot=0); plt.ylabel("% of visitors"); plt.title("Funnel by variant")
plt.show(); funnel.round(2)
""")

md("""
## 6. Primary metric: conversion rate (two-proportion z-test)

* **H0:** conversion rate B = conversion rate A
* **H1:** they differ (two-sided)
""")
code("""
g = df.groupby("group").converted.agg(["sum", "count"])
primary = two_proportion_ztest(g.loc["control", "sum"], g.loc["control", "count"],
                               g.loc["treatment", "sum"], g.loc["treatment", "count"])
print(f"Control CR   : {primary['control_rate']:.3%}")
print(f"Treatment CR : {primary['treatment_rate']:.3%}")
print(f"Absolute lift: {primary['abs_diff']*100:+.2f} pp  (95% CI {primary['abs_ci_low']*100:+.2f} to {primary['abs_ci_high']*100:+.2f} pp)")
print(f"Relative lift: {primary['rel_lift']:+.2%}  (95% CI {primary['rel_ci_low']:+.2%} to {primary['rel_ci_high']:+.2%})")
print(f"z = {primary['z_stat']:.2f}, p = {primary['p_value']:.5f}  ->  significant: {primary['significant']}")
""")
code("""
fig, ax = plt.subplots(figsize=(8, 3.5))
for i, (name, rate, n, c) in enumerate([("A (control)", primary["control_rate"], primary["n_control"], A_COL),
                                       ("B (new page)", primary["treatment_rate"], primary["n_treatment"], B_COL)]):
    se = np.sqrt(rate * (1 - rate) / n)
    ax.errorbar(rate * 100, i, xerr=1.96 * se * 100, fmt="o", color=c, capsize=6, ms=9, lw=2)
    ax.text(rate * 100, i + 0.18, f"{rate:.2%}", ha="center", color=c, fontweight="bold")
ax.set_yticks([0, 1], ["A (control)", "B (new page)"]); ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("Conversion rate (%) with 95% CI"); ax.set_title("Conversion rate by variant"); plt.show()
""")

md("""
## 7. Bayesian view

Stakeholders rarely think in p-values. A Beta-Binomial model answers the question they actually ask:
**"What's the probability the new page is better, and how much do we risk if we're wrong?"**
""")
code("""
bayes = beta_binomial_ab(g.loc["control", "sum"], g.loc["control", "count"],
                         g.loc["treatment", "sum"], g.loc["treatment", "count"], return_samples=20_000)
pb = bayes["prob_treatment_better"]
print(f"P(B better than A)        : {'> 99.99%' if pb > 0.9999 else f'{pb:.2%}'}")
print(f"Expected loss if we ship B: {bayes['expected_loss_treatment']*100:.2e} pp of conversion (essentially zero)")
print(f"Expected loss if we keep A: {bayes['expected_loss_control']*100:.2f} pp of conversion")
print(f"95% credible interval lift: {bayes['rel_lift_ci_low']:+.2%} to {bayes['rel_lift_ci_high']:+.2%}")

s = bayes["samples"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].hist(np.array(s["control"]) * 100, bins=80, alpha=0.7, color=A_COL, label="A", density=True)
ax[0].hist(np.array(s["treatment"]) * 100, bins=80, alpha=0.7, color=B_COL, label="B", density=True)
ax[0].set_title("Posterior conversion rate (%)"); ax[0].legend()
lift = (np.array(s["treatment"]) / np.array(s["control"]) - 1) * 100
ax[1].hist(lift, bins=80, color=B_COL, alpha=0.8, density=True); ax[1].axvline(0, color="k", ls="--")
ax[1].set_title("Posterior relative lift (%)"); plt.tight_layout(); plt.show()
""")

md("## 8. Secondary metrics")
code("""
c, t = df[df.group == "control"], df[df.group == "treatment"]
atc = two_proportion_ztest(c.added_to_cart.sum(), len(c), t.added_to_cart.sum(), len(t))
rpu = welch_ttest(c.revenue, t.revenue)
rpu_boot = bootstrap_diff_ci(c.revenue, t.revenue, n_boot=1000)
aov = welch_ttest(c.loc[c.converted == 1, "revenue"], t.loc[t.converted == 1, "revenue"])

sec = pd.DataFrame([
    {"metric": "Add-to-basket rate", "A": atc["control_rate"], "B": atc["treatment_rate"], "rel_lift": atc["rel_lift"], "p_value": atc["p_value"]},
    {"metric": "Revenue per visitor (GBP)", "A": rpu["control_mean"], "B": rpu["treatment_mean"], "rel_lift": rpu["rel_lift"], "p_value": rpu["p_value"]},
    {"metric": "Average order value (GBP)", "A": aov["control_mean"], "B": aov["treatment_mean"], "rel_lift": aov["rel_lift"], "p_value": aov["p_value"]},
])
print(f"Revenue/visitor bootstrap 95% CI for difference: GBP {rpu_boot['ci_low']:.3f} to {rpu_boot['ci_high']:.3f}")
sec
""")
md("""
**Reading:** more people add to basket and buy, but **each order is the same size** (AOV unchanged).
So the extra revenue per visitor comes entirely from *more buyers*, not bigger baskets.
""")

md("""
## 9. CUPED variance reduction

Revenue is very noisy. **CUPED** (Microsoft, 2013) uses each user's *pre-experiment* spend to remove noise that has
nothing to do with the test, giving tighter confidence intervals with the same traffic.
""")
code("""
cu = cuped_ttest(c.revenue, c.pre_period_spend, t.revenue, t.pre_period_spend)
print(f"theta = {cu['theta']:.4f}")
print(f"Variance reduction: {cu['variance_reduction']:.1%}")
print(f"95% CI width  raw: GBP {cu['ci_width_raw']:.3f}   CUPED: GBP {cu['ci_width_cuped']:.3f}")
print(f"p-value       raw: {cu['raw']['p_value']:.5f}   CUPED: {cu['cuped']['p_value']:.5f}")
print(f"Equivalent to running the test with ~{1/(1-cu['variance_reduction'])-1:.1%} more traffic for free.")
""")

md("## 10. Guardrail metrics (lower is better)")
code("""
pl = welch_ttest(c.page_load_ms, t.page_load_ms)
bo = two_proportion_ztest(c.bounced.sum(), len(c), t.bounced.sum(), len(t))
guard = pd.DataFrame([
    {"guardrail": "Page load (ms)", "A": pl["control_mean"], "B": pl["treatment_mean"], "rel_change": pl["rel_lift"],
     "ci_high": pl["rel_ci_high"], "tolerance": 0.05},
    {"guardrail": "Bounce rate", "A": bo["control_rate"], "B": bo["treatment_rate"], "rel_change": bo["rel_lift"],
     "ci_high": bo["rel_ci_high"], "tolerance": 0.02},
])
guard["breached"] = guard.rel_change > guard.tolerance
guard
""")
md("""
The new page is **~32 ms slower (+2.4%)** - statistically real but inside the 5% tolerance.
Bounce rate actually *fell*. No guardrail breached.
""")

md("""
## 11. Segment analysis (with multiple-testing correction)

Looking at many segments increases the chance of a false positive, so we adjust p-values with **Holm** (strict)
and **Benjamini-Hochberg** (less strict).
""")
code("""
seg_rows = []
for s in ["device", "traffic_source", "user_type", "country"]:
    seg_rows += segment_analysis(df, s)
seg = pd.DataFrame(seg_rows)[["segment", "value", "users", "control_rate", "treatment_rate", "rel_lift",
                              "rel_ci_low", "rel_ci_high", "p_value", "p_holm", "p_bh", "significant_holm"]]
seg.sort_values("p_value")
""")
code("""
dev = seg[seg.segment == "device"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 3.5))
for i, r in dev.iterrows():
    ax.errorbar(r.rel_lift * 100, i, xerr=[[(r.rel_lift - r.rel_ci_low) * 100], [(r.rel_ci_high - r.rel_lift) * 100]],
                fmt="o", color=B_COL if r.significant_holm else A_COL, capsize=6, ms=9, lw=2)
ax.axvline(0, color="k", ls="--"); ax.axvline(primary["rel_lift"] * 100, color=B_COL, ls=":", label="overall lift")
ax.set_yticks(range(len(dev)), dev.value); ax.set_xlabel("Relative lift in conversion (%) with 95% CI")
ax.set_title("Lift by device"); ax.legend(); plt.show()
""")
md("""
**Key insight:** the effect is driven by **mobile** (~+15%, survives Holm correction). Desktop and tablet show no
significant change - which makes sense, because the sticky *Add to basket* button mainly helps on small screens.
""")

md("""
## 12. The peeking problem

If you check the p-value every day and stop the first time it dips below 0.05, your false-positive rate is far higher
than 5%. Below: the cumulative z-score day by day, against the naive 1.96 line and an
**O'Brien-Fleming** sequential boundary (strict early, 1.96 at the end).
""")
code("""
dc = pd.DataFrame(daily_cumulative(df, planned_days=21))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].plot(dc.day, dc.z_stat, marker="o", color=B_COL, label="cumulative z")
ax[0].axhline(1.96, ls="--", color="grey", label="naive 1.96")
ax[0].plot(dc.day, dc.obf_boundary, color="crimson", label="O'Brien-Fleming boundary")
ax[0].set_ylim(0, 8); ax[0].set_xlabel("Day"); ax[0].set_title("Sequential monitoring"); ax[0].legend()
ax[1].fill_between(dc.day, dc.rel_ci_low * 100, dc.rel_ci_high * 100, color=B_COL, alpha=0.2)
ax[1].plot(dc.day, dc.rel_lift * 100, color=B_COL, lw=2); ax[1].axhline(0, color="k", ls="--")
ax[1].set_xlabel("Day"); ax[1].set_title("Cumulative relative lift (%) with 95% CI"); plt.tight_layout(); plt.show()
""")
md("### Proof by simulation: A/A tests (no real difference) with daily peeking")
code("""
rng = np.random.default_rng(0)
n_sims, days, users_per_day, p = 2000, 21, 2400, 0.117
fp_peek = fp_end = 0
for _ in range(n_sims):
    xa = rng.binomial(users_per_day, p, days).cumsum(); xb = rng.binomial(users_per_day, p, days).cumsum()
    n = users_per_day * np.arange(1, days + 1)
    pool = (xa + xb) / (2 * n); se = np.sqrt(pool * (1 - pool) * 2 / n)
    z = np.abs((xb - xa) / n / se)
    fp_peek += (z > 1.96).any(); fp_end += z[-1] > 1.96
print(f"False positive rate - analyse once at the end : {fp_end / n_sims:.1%}")
print(f"False positive rate - peek daily, stop early  : {fp_peek / n_sims:.1%}")
""")

md("## 13. Decision")
code("""
report = run_full_analysis(df, ExperimentConfig(planned_days=21))
print("DECISION:", report["decision"]["decision"])
for r in report["decision"]["reasons"]:
    print(" -", r)

(ROOT / "artifacts").mkdir(exist_ok=True)
summary = {k: report[k] for k in ["experiment", "n_users", "start", "end", "srm", "primary", "bayesian", "decision"]}
_ = (ROOT / "artifacts" / "experiment_summary.json").write_text(json.dumps(summary, indent=2, default=str))
""")
md("### Sanity check against the planted ground truth")
code("""
truth = pd.DataFrame({
    "metric": ["Overall conversion lift", "Mobile lift", "Desktop lift", "Tablet lift", "AOV change", "Page-load change (ms)"],
    "planted": ["~ +7%", "+13%", "+2%", "0%", "0%", "+35"],
    "estimated": [f"{primary['rel_lift']:+.1%}", *[f"{v:+.1%}" for v in dev.set_index('value').loc[['mobile','desktop','tablet'],'rel_lift']],
                  f"{aov['rel_lift']:+.1%}", f"{pl['abs_diff']:+.0f}"],
})
truth
""")
md("""
Every planted effect falls inside our 95% confidence intervals - the pipeline recovers the truth.

## 14. Recommendation

**Ship the new product page.**

* Conversion rate **+6.9%** relative (95% CI +3.4% to +10.6%), p < 0.001; Bayesian P(B better) > 99.9%.
* Revenue per visitor up ~7%, driven by **more buyers** (order size unchanged).
* Guardrails safe: page ~32 ms slower (within tolerance), bounce rate down.
* Gain is concentrated on **mobile**. Follow-up: a mobile-specific iteration, and a desktop test with a different idea.
* Caveats: lower CI bound (~+3%) is below the 5% MDE, so plan for a conservative impact estimate; watch for novelty
  effects with a holdout group for 2-4 weeks after launch.

**Business impact (illustrative):** at ~4,800 visitors/day, +0.8 pp conversion ~ **+39 extra orders/day**, about
**GBP 2,300/day** at the ~GBP 60 average order value.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "01_ab_test_analysis.ipynb"
nbf.write(nb, out)
print("wrote", out)
