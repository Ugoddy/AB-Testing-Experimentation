"""Experiment design: sample size, minimum detectable effect and run time."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _z(alpha: float, power: float, two_sided: bool) -> tuple[float, float]:
    z_alpha = stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)
    return z_alpha, stats.norm.ppf(power)


def sample_size_proportions(
    baseline_rate: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> dict:
    """Users needed per group to detect a relative lift in a conversion rate.

    ratio = n_treatment / n_control (1.0 = 50/50 split).
    """
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate must be between 0 and 1")
    if mde_relative == 0:
        raise ValueError("mde_relative cannot be 0")
    p1 = baseline_rate
    p2 = baseline_rate * (1 + mde_relative)
    if not 0 < p2 < 1:
        raise ValueError("baseline_rate * (1 + mde_relative) must be between 0 and 1")
    z_a, z_b = _z(alpha, power, two_sided)
    p_bar = (p1 + ratio * p2) / (1 + ratio)
    num = (
        z_a * math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / ratio))
        + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)
    ) ** 2
    n_c = math.ceil(num / (p2 - p1) ** 2)
    n_t = math.ceil(n_c * ratio)
    return {
        "baseline_rate": baseline_rate,
        "target_rate": p2,
        "mde_relative": mde_relative,
        "mde_absolute": p2 - p1,
        "alpha": alpha,
        "power": power,
        "n_control": n_c,
        "n_treatment": n_t,
        "n_total": n_c + n_t,
    }


def sample_size_means(
    std_dev: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> dict:
    """Users needed per group to detect an absolute change in a mean (e.g. revenue/user)."""
    if std_dev <= 0 or mde_absolute == 0:
        raise ValueError("std_dev must be > 0 and mde_absolute non-zero")
    z_a, z_b = _z(alpha, power, two_sided)
    n_c = math.ceil((1 + 1 / ratio) * (std_dev * (z_a + z_b) / mde_absolute) ** 2)
    n_t = math.ceil(n_c * ratio)
    return {"std_dev": std_dev, "mde_absolute": mde_absolute, "alpha": alpha, "power": power,
            "n_control": n_c, "n_treatment": n_t, "n_total": n_c + n_t}


def mde_for_sample_size(
    baseline_rate: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True
) -> dict:
    """Smallest relative lift we can reliably detect with n users per group."""
    z_a, z_b = _z(alpha, power, two_sided)
    se = math.sqrt(2 * baseline_rate * (1 - baseline_rate) / n_per_group)
    mde_abs = (z_a + z_b) * se
    return {"baseline_rate": baseline_rate, "n_per_group": n_per_group,
            "mde_absolute": mde_abs, "mde_relative": mde_abs / baseline_rate}


def achieved_power(baseline_rate: float, true_rel_lift: float, n_per_group: int, alpha: float = 0.05) -> float:
    """Power of a two-sided z-test for a given true lift and sample size."""
    p1, p2 = baseline_rate, baseline_rate * (1 + true_rel_lift)
    se = math.sqrt(p1 * (1 - p1) / n_per_group + p2 * (1 - p2) / n_per_group)
    z_a = stats.norm.ppf(1 - alpha / 2)
    shift = abs(p2 - p1) / se
    return float(stats.norm.cdf(shift - z_a) + stats.norm.cdf(-shift - z_a))


def estimate_duration_days(n_total: int, daily_traffic: int, traffic_share: float = 1.0) -> dict:
    """How long the test must run. Rounded UP to whole weeks to cover weekly seasonality."""
    if daily_traffic <= 0 or not 0 < traffic_share <= 1:
        raise ValueError("daily_traffic must be > 0 and traffic_share in (0, 1]")
    days = math.ceil(n_total / (daily_traffic * traffic_share))
    weeks = max(1, math.ceil(days / 7))
    return {"days_needed": days, "recommended_days": weeks * 7, "recommended_weeks": weeks}


def power_curve(baseline_rate: float, n_per_group: int, alpha: float = 0.05, max_lift: float = 0.2, points: int = 41) -> dict:
    lifts = np.linspace(0, max_lift, points)
    return {"rel_lift": lifts.tolist(),
            "power": [achieved_power(baseline_rate, l, n_per_group, alpha) if l > 0 else alpha for l in lifts]}
