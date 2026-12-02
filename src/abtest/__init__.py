"""abtest - a small, tested A/B testing statistics library."""
from .analysis import ExperimentConfig, clean, daily_cumulative, run_full_analysis, segment_analysis
from .bayes import beta_binomial_ab
from .power import (
    achieved_power,
    estimate_duration_days,
    mde_for_sample_size,
    power_curve,
    sample_size_means,
    sample_size_proportions,
)
from .stats import (
    benjamini_hochberg,
    bootstrap_diff_ci,
    cuped_adjust,
    cuped_ttest,
    holm_correction,
    obrien_fleming_boundary,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
    welch_ttest_summary,
)

__version__ = "1.0.0"
