"""
Core frequentist statistics for A/B tests.

Every function returns plain Python types (dicts of floats / bools / str) so the
results can be sent straight back from the API as JSON.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# 1. Sample Ratio Mismatch (SRM) - is the traffic split what we asked for?
# --------------------------------------------------------------------------- #
def srm_check(n_control: int, n_treatment: int, expected_ratio: float = 0.5, threshold: float = 0.001) -> dict:
    """Chi-square goodness-of-fit test on the split of users between groups.

    A tiny p-value (< 0.001 by convention) means the randomisation or the
    logging is broken and the experiment results should NOT be trusted.
    """
    total = n_control + n_treatment
    if total == 0:
        raise ValueError("No users in either group")
    expected = np.array([total * expected_ratio, total * (1 - expected_ratio)])
    observed = np.array([n_control, n_treatment])
    chi2, p = stats.chisquare(observed, expected)
    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "observed_ratio_control": float(n_control / total),
        "expected_ratio_control": float(expected_ratio),
        "chi2": float(chi2),
        "p_value": float(p),
        "srm_detected": bool(p < threshold),
    }


# --------------------------------------------------------------------------- #
# 2. Conversion-type metrics (0/1 outcomes)
# --------------------------------------------------------------------------- #
def two_proportion_ztest(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    """Two-sided z-test for a difference in proportions.

    Returns absolute and relative lift with confidence intervals. The relative
    lift CI uses the delta method on log(p_t / p_c).
    """
    if min(n_c, n_t) <= 0:
        raise ValueError("Both groups need at least one user")
    if not (0 <= x_c <= n_c and 0 <= x_t <= n_t):
        raise ValueError("Conversions must be between 0 and the number of users")

    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c
    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = diff / se_pool if se_pool > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    z_crit = stats.norm.ppf(1 - alpha / 2)
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    ci_abs = (diff - z_crit * se_unpooled, diff + z_crit * se_unpooled)

    if p_c > 0 and p_t > 0:
        rel = p_t / p_c - 1
        se_log = np.sqrt((1 - p_c) / (n_c * p_c) + (1 - p_t) / (n_t * p_t))
        log_ratio = np.log(p_t / p_c)
        ci_rel = (np.exp(log_ratio - z_crit * se_log) - 1, np.exp(log_ratio + z_crit * se_log) - 1)
    else:
        rel, ci_rel = float("nan"), (float("nan"), float("nan"))

    return {
        "metric_type": "proportion",
        "control_rate": float(p_c),
        "treatment_rate": float(p_t),
        "n_control": int(n_c),
        "n_treatment": int(n_t),
        "abs_diff": float(diff),
        "abs_ci_low": float(ci_abs[0]),
        "abs_ci_high": float(ci_abs[1]),
        "rel_lift": float(rel),
        "rel_ci_low": float(ci_rel[0]),
        "rel_ci_high": float(ci_rel[1]),
        "z_stat": float(z),
        "p_value": float(p_value),
        "alpha": alpha,
        "significant": bool(p_value < alpha),
    }


# --------------------------------------------------------------------------- #
# 3. Continuous metrics (revenue per user, page-load time, ...)
# --------------------------------------------------------------------------- #
def welch_ttest_summary(
    mean_c: float, sd_c: float, n_c: int, mean_t: float, sd_t: float, n_t: int, alpha: float = 0.05
) -> dict:
    """Welch's t-test from summary statistics (no equal-variance assumption)."""
    if min(n_c, n_t) < 2:
        raise ValueError("Each group needs at least 2 users")
    var_c, var_t = sd_c**2 / n_c, sd_t**2 / n_t
    se = np.sqrt(var_c + var_t)
    diff = mean_t - mean_c
    dof = (var_c + var_t) ** 2 / (var_c**2 / (n_c - 1) + var_t**2 / (n_t - 1)) if se > 0 else n_c + n_t - 2
    t = diff / se if se > 0 else 0.0
    p_value = 2 * (1 - stats.t.cdf(abs(t), dof))
    t_crit = stats.t.ppf(1 - alpha / 2, dof)
    rel = diff / mean_c if mean_c != 0 else float("nan")
    return {
        "metric_type": "mean",
        "control_mean": float(mean_c),
        "treatment_mean": float(mean_t),
        "n_control": int(n_c),
        "n_treatment": int(n_t),
        "abs_diff": float(diff),
        "abs_ci_low": float(diff - t_crit * se),
        "abs_ci_high": float(diff + t_crit * se),
        "rel_lift": float(rel),
        "rel_ci_low": float((diff - t_crit * se) / mean_c) if mean_c else float("nan"),
        "rel_ci_high": float((diff + t_crit * se) / mean_c) if mean_c else float("nan"),
        "t_stat": float(t),
        "dof": float(dof),
        "p_value": float(p_value),
        "alpha": alpha,
        "significant": bool(p_value < alpha),
    }


def welch_ttest(control: Sequence[float], treatment: Sequence[float], alpha: float = 0.05) -> dict:
    """Welch's t-test on raw per-user values."""
    c, t = np.asarray(control, dtype=float), np.asarray(treatment, dtype=float)
    return welch_ttest_summary(c.mean(), c.std(ddof=1), len(c), t.mean(), t.std(ddof=1), len(t), alpha)


def bootstrap_diff_ci(
    control: Sequence[float],
    treatment: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap CI for the difference in means - robust to skewed revenue data."""
    rng = np.random.default_rng(seed)
    c, t = np.asarray(control, dtype=float), np.asarray(treatment, dtype=float)
    # Resample means via the multinomial trick (fast, memory-light)
    boot_c = np.array([c[rng.integers(0, len(c), len(c))].mean() for _ in range(n_boot)])
    boot_t = np.array([t[rng.integers(0, len(t), len(t))].mean() for _ in range(n_boot)])
    diffs = boot_t - boot_c
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(t.mean() - c.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot}


# --------------------------------------------------------------------------- #
# 4. CUPED variance reduction
# --------------------------------------------------------------------------- #
def cuped_adjust(y: Sequence[float], x: Sequence[float]) -> tuple[np.ndarray, float]:
    """Return CUPED-adjusted outcome  y - theta * (x - mean(x)).

    x is a PRE-experiment covariate (e.g. spend in the 30 days before the test)
    so it cannot be affected by the treatment. theta = cov(x, y) / var(x).
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    var_x = x.var(ddof=1)
    theta = float(np.cov(x, y, ddof=1)[0, 1] / var_x) if var_x > 0 else 0.0
    return y - theta * (x - x.mean()), theta


def cuped_ttest(
    y_control: Sequence[float],
    x_control: Sequence[float],
    y_treatment: Sequence[float],
    x_treatment: Sequence[float],
    alpha: float = 0.05,
) -> dict:
    """Welch t-test before and after CUPED, plus the variance reduction achieved."""
    y = np.concatenate([np.asarray(y_control, float), np.asarray(y_treatment, float)])
    x = np.concatenate([np.asarray(x_control, float), np.asarray(x_treatment, float)])
    y_adj, theta = cuped_adjust(y, x)
    n_c = len(y_control)
    raw = welch_ttest(y[:n_c], y[n_c:], alpha)
    adj = welch_ttest(y_adj[:n_c], y_adj[n_c:], alpha)
    var_reduction = 1 - y_adj.var(ddof=1) / y.var(ddof=1) if y.var(ddof=1) > 0 else 0.0
    # CUPED keeps the mean of y unchanged overall, so report lift vs raw control mean
    adj["rel_lift"] = adj["abs_diff"] / raw["control_mean"] if raw["control_mean"] else float("nan")
    adj["rel_ci_low"] = adj["abs_ci_low"] / raw["control_mean"] if raw["control_mean"] else float("nan")
    adj["rel_ci_high"] = adj["abs_ci_high"] / raw["control_mean"] if raw["control_mean"] else float("nan")
    return {
        "theta": theta,
        "variance_reduction": float(var_reduction),
        "raw": raw,
        "cuped": adj,
        "ci_width_raw": raw["abs_ci_high"] - raw["abs_ci_low"],
        "ci_width_cuped": adj["abs_ci_high"] - adj["abs_ci_low"],
    }


# --------------------------------------------------------------------------- #
# 5. Multiple-testing corrections (for segment deep-dives)
# --------------------------------------------------------------------------- #
def holm_correction(p_values: Iterable[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error rate)."""
    p = np.asarray(list(p_values), dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def benjamini_hochberg(p_values: Iterable[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (controls false discovery rate)."""
    p = np.asarray(list(p_values), dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adjusted = np.empty(m)
    running_min = 1.0
    for i, idx in enumerate(order):
        rank = m - i
        running_min = min(running_min, p[idx] * m / rank)
        adjusted[idx] = running_min
    return adjusted.tolist()


# --------------------------------------------------------------------------- #
# 6. Sequential monitoring helper
# --------------------------------------------------------------------------- #
def obrien_fleming_boundary(information_fraction: float, alpha: float = 0.05) -> float:
    """Approximate O'Brien-Fleming z boundary at a given information fraction.

    Early looks need a much bigger z to stop; at t = 1 it equals the usual 1.96.
    (Lan-DeMets style approximation z_{alpha/2} / sqrt(t).)
    """
    t = float(np.clip(information_fraction, 1e-6, 1.0))
    return float(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t))
