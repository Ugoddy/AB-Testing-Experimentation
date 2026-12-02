"""
Generate the simulated e-commerce A/B test dataset.

Scenario
--------
An online store tests a redesigned PRODUCT PAGE (variant B / "treatment":
bigger images, sticky "Add to basket" button, reviews moved above the fold)
against the current page (variant A / "control").

Every visitor who lands on a product page during the 21-day test window is
randomly assigned 50/50. We record whether they added to basket, whether they
bought, how much they spent, plus guardrail metrics (page load time, bounce).

Because the data is simulated, we KNOW the true effect we planted, which lets
us check that the analysis recovers it:
  * overall relative conversion lift  ~ +7%
  * lift is concentrated on MOBILE (~ +13%); desktop ~ +2%; tablet ~ 0%
  * average order value is unchanged
  * the new page is ~35 ms slower (guardrail limit is +100 ms)

Run:  python scripts/generate_data.py            -> data/ab_test_data.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TRUE_EFFECTS = {
    "conversion_rel_lift": {"mobile": 0.13, "desktop": 0.02, "tablet": 0.0},
    "atc_rel_lift": {"mobile": 0.09, "desktop": 0.02, "tablet": 0.0},
    "page_load_delta_ms": 35,
    "bounce_rel_change": -0.04,
}


def generate(n_users: int = 100_000, seed: int = 42, start: str = "2026-10-05", days: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    user_id = rng.choice(np.arange(1_000_000, 9_999_999), size=n_users, replace=False)
    group = rng.choice(["control", "treatment"], size=n_users, p=[0.5, 0.5])
    treat = (group == "treatment").astype(int)

    # Traffic ramps a bit on weekends
    day_offsets = np.arange(days)
    weekday = (pd.Timestamp(start) + pd.to_timedelta(day_offsets, unit="D")).dayofweek
    day_weights = np.where(weekday >= 5, 1.25, 1.0)
    day = rng.choice(day_offsets, size=n_users, p=day_weights / day_weights.sum())
    seconds = rng.integers(0, 86_400, size=n_users)
    ts = pd.Timestamp(start) + pd.to_timedelta(day, unit="D") + pd.to_timedelta(seconds, unit="s")

    device = rng.choice(["mobile", "desktop", "tablet"], size=n_users, p=[0.60, 0.32, 0.08])
    source = rng.choice(
        ["organic", "paid_search", "social", "email", "direct"], size=n_users, p=[0.34, 0.24, 0.18, 0.10, 0.14]
    )
    user_type = rng.choice(["new", "returning"], size=n_users, p=[0.62, 0.38])
    country = rng.choice(["UK", "US", "DE", "FR", "Other"], size=n_users, p=[0.45, 0.25, 0.10, 0.10, 0.10])

    # Latent purchase propensity -> drives BOTH pre-period spend and in-test behaviour
    # (this is what makes CUPED variance reduction work)
    propensity = rng.normal(0, 1, n_users) + np.where(user_type == "returning", 0.6, 0.0)

    # Pre-experiment 30-day spend (CUPED covariate)
    pre_buy_prob = 1 / (1 + np.exp(-(-1.4 + 1.3 * propensity)))
    pre_spend = np.where(
        rng.random(n_users) < pre_buy_prob,
        rng.lognormal(mean=3.6 + 0.35 * propensity, sigma=0.55, size=n_users),
        0.0,
    ).round(2)

    # Baseline add-to-cart and conversion probabilities
    dev_atc = pd.Series(device).map({"mobile": -0.15, "desktop": 0.15, "tablet": 0.0}).to_numpy()
    src_atc = pd.Series(source).map(
        {"organic": 0.0, "paid_search": 0.10, "social": -0.30, "email": 0.35, "direct": 0.15}
    ).to_numpy()
    base_atc_logit = -1.05 + dev_atc + src_atc + 0.65 * propensity
    p_atc = 1 / (1 + np.exp(-base_atc_logit))
    atc_lift = pd.Series(device).map(TRUE_EFFECTS["atc_rel_lift"]).to_numpy()
    p_atc = np.clip(p_atc * (1 + treat * atc_lift), 0, 0.98)
    added_to_cart = (rng.random(n_users) < p_atc).astype(int)

    # Conversion only possible after add-to-cart. Calibrate so overall CR ~ 10.5%
    dev_cv = pd.Series(device).map({"mobile": -0.20, "desktop": 0.20, "tablet": 0.0}).to_numpy()
    base_cv_logit = -0.85 + dev_cv + 0.55 * propensity
    p_cv_given_atc = 1 / (1 + np.exp(-base_cv_logit))
    # Express the planted conversion lift on the unconditional rate
    cv_lift = pd.Series(device).map(TRUE_EFFECTS["conversion_rel_lift"]).to_numpy()
    extra = (1 + cv_lift) / (1 + atc_lift)  # part of lift not explained by more add-to-carts
    p_cv_given_atc = np.clip(p_cv_given_atc * np.where(treat == 1, extra, 1.0), 0, 0.98)
    converted = (added_to_cart * (rng.random(n_users) < p_cv_given_atc)).astype(int)

    # Revenue: order value unchanged by the treatment (true AOV effect = 0)
    aov = rng.lognormal(mean=3.8 + 0.18 * propensity, sigma=0.45, size=n_users)
    revenue = np.where(converted == 1, aov, 0.0).round(2)

    # Guardrails
    page_load_ms = rng.gamma(shape=9, scale=130, size=n_users) + np.where(device == "mobile", 250, 0)
    page_load_ms = (page_load_ms + treat * TRUE_EFFECTS["page_load_delta_ms"]).round(0).astype(int)
    p_bounce = np.clip(0.42 - 0.05 * propensity, 0.05, 0.9) * (1 + treat * TRUE_EFFECTS["bounce_rel_change"])
    bounced = np.where(added_to_cart == 1, 0, (rng.random(n_users) < p_bounce).astype(int))

    df = pd.DataFrame(
        {
            "user_id": user_id,
            "timestamp": ts,
            "group": group,
            "variant": np.where(treat == 1, "B", "A"),
            "device": device,
            "traffic_source": source,
            "user_type": user_type,
            "country": country,
            "pre_period_spend": pre_spend,
            "added_to_cart": added_to_cart,
            "converted": converted,
            "revenue": revenue,
            "page_load_ms": page_load_ms,
            "bounced": bounced,
        }
    ).sort_values("timestamp", ignore_index=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-users", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "ab_test_data.csv")
    args = parser.parse_args()

    df = generate(args.n_users, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows -> {args.out}")
    print(df.groupby("group")[["added_to_cart", "converted", "revenue", "page_load_ms", "bounced"]].mean().round(4))


if __name__ == "__main__":
    main()
