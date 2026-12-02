"""
A/B Testing API (FastAPI)

Run locally:   uvicorn api.main:app --reload        -> http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import io
import logging
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abtest import (  # noqa: E402
    ExperimentConfig,
    __version__,
    beta_binomial_ab,
    estimate_duration_days,
    run_full_analysis,
    sample_size_proportions,
    srm_check,
    two_proportion_ztest,
    welch_ttest_summary,
)

from .schemas import (  # noqa: E402
    HealthResponse,
    MeanTestRequest,
    ProportionTestRequest,
    SampleSizeRequest,
    SRMRequest,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("abtest-api")

DATA_PATH = Path(os.getenv("AB_DATA_PATH", ROOT / "data" / "ab_test_data.csv"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

app = FastAPI(
    title="A/B Testing Experimentation API",
    description="Statistical engine for online experiments: SRM checks, frequentist & Bayesian tests, "
                "CUPED, segment analysis, sample-size planning and ship/no-ship decisions.",
    version=__version__,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _json_safe(obj):
    """Replace NaN/inf with None so responses are valid JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


@lru_cache(maxsize=1)
def _bundled_report() -> dict:
    log.info("Analysing bundled dataset %s", DATA_PATH)
    return _json_safe(run_full_analysis(pd.read_csv(DATA_PATH)))


@app.get("/", include_in_schema=False)
def root():
    return {"message": "A/B Testing API - see /docs"}


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok", "version": __version__, "dataset_loaded": DATA_PATH.exists()}


@app.post("/srm-check")
def srm(req: SRMRequest):
    if req.control_users + req.treatment_users == 0:
        raise HTTPException(422, "No users supplied")
    return srm_check(req.control_users, req.treatment_users, req.expected_ratio)


@app.post("/analyze/proportions")
def analyze_proportions(req: ProportionTestRequest):
    """Conversion-rate test from aggregated counts (z-test + optional Bayesian)."""
    res = {
        "frequentist": two_proportion_ztest(req.control_conversions, req.control_users,
                                            req.treatment_conversions, req.treatment_users, req.alpha),
        "srm": srm_check(req.control_users, req.treatment_users),
    }
    if req.include_bayesian:
        res["bayesian"] = beta_binomial_ab(req.control_conversions, req.control_users,
                                           req.treatment_conversions, req.treatment_users)
    return _json_safe(res)


@app.post("/analyze/means")
def analyze_means(req: MeanTestRequest):
    """Welch t-test from summary statistics (e.g. revenue per user)."""
    return _json_safe(welch_ttest_summary(req.control_mean, req.control_std, req.control_users,
                                          req.treatment_mean, req.treatment_std, req.treatment_users, req.alpha))


@app.post("/sample-size")
def sample_size(req: SampleSizeRequest):
    try:
        res = sample_size_proportions(req.baseline_rate, req.mde_relative, req.alpha, req.power, req.ratio)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if req.daily_traffic:
        res["duration"] = estimate_duration_days(res["n_total"], req.daily_traffic, req.traffic_share)
    return res


@app.get("/experiment/report")
def experiment_report(section: str | None = Query(None, description="Optional single section, e.g. 'primary'")):
    """Full analysis of the bundled product-page experiment."""
    if not DATA_PATH.exists():
        raise HTTPException(404, f"Dataset not found at {DATA_PATH}. Run scripts/generate_data.py")
    report = _bundled_report()
    if section:
        if section not in report:
            raise HTTPException(404, f"Unknown section '{section}'. Options: {list(report)}")
        return report[section]
    return report


@app.post("/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(..., description="CSV with at least 'group' and 'converted' columns"),
    alpha: float = Query(0.05, gt=0, lt=0.5),
    experiment_name: str = Query("Uploaded experiment"),
):
    """Upload your own per-user experiment CSV and get the full report back."""
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, "Could not read the file as CSV") from e
    try:
        report = run_full_analysis(df, ExperimentConfig(name=experiment_name, alpha=alpha, planned_days=None))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return _json_safe(report)
