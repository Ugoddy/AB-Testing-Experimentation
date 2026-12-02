"""Bayesian A/B testing for conversion metrics (Beta-Binomial model)."""
from __future__ import annotations

import numpy as np


def beta_binomial_ab(
    x_c: int,
    n_c: int,
    x_t: int,
    n_t: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    draws: int = 200_000,
    seed: int = 0,
    return_samples: int = 0,
) -> dict:
    """Posterior comparison of two conversion rates.

    With a Beta(a, b) prior and binomial data, the posterior for each group is
    Beta(a + conversions, b + non-conversions). We sample from both posteriors
    to answer business questions directly:

      * prob_treatment_better : P(rate_B > rate_A | data)
      * expected_loss_*       : average conversion we give up if we pick that
                                variant and it is actually the worse one
      * credible interval     : 95% interval for the relative lift
    """
    if min(n_c, n_t) <= 0:
        raise ValueError("Both groups need at least one user")
    rng = np.random.default_rng(seed)
    a_c, b_c = prior_alpha + x_c, prior_beta + n_c - x_c
    a_t, b_t = prior_alpha + x_t, prior_beta + n_t - x_t
    s_c = rng.beta(a_c, b_c, draws)
    s_t = rng.beta(a_t, b_t, draws)
    lift = s_t / s_c - 1

    out = {
        "posterior_control": {"alpha": float(a_c), "beta": float(b_c), "mean": float(a_c / (a_c + b_c))},
        "posterior_treatment": {"alpha": float(a_t), "beta": float(b_t), "mean": float(a_t / (a_t + b_t))},
        "prob_treatment_better": float((s_t > s_c).mean()),
        "expected_loss_treatment": float(np.maximum(s_c - s_t, 0).mean()),
        "expected_loss_control": float(np.maximum(s_t - s_c, 0).mean()),
        "rel_lift_mean": float(lift.mean()),
        "rel_lift_ci_low": float(np.percentile(lift, 2.5)),
        "rel_lift_ci_high": float(np.percentile(lift, 97.5)),
        "draws": draws,
    }
    if return_samples:
        idx = rng.choice(draws, size=min(return_samples, draws), replace=False)
        out["samples"] = {"control": s_c[idx].tolist(), "treatment": s_t[idx].tolist()}
    return out
