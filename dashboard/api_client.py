"""
Thin client: use the FastAPI service when it is reachable, otherwise fall back
to running the same `abtest` library locally (so the dashboard never breaks).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abtest import ExperimentConfig, estimate_duration_days, run_full_analysis, sample_size_proportions  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DATA_PATH = Path(os.getenv("AB_DATA_PATH", ROOT / "data" / "ab_test_data.csv"))
TIMEOUT = 30


def api_available() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def bundled_report(use_api: bool) -> dict:
    if use_api:
        r = requests.get(f"{API_URL}/experiment/report", timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    return run_full_analysis(pd.read_csv(DATA_PATH))


def upload_report(csv_bytes: bytes, name: str, alpha: float, use_api: bool) -> dict:
    if use_api:
        r = requests.post(f"{API_URL}/analyze/upload", params={"alpha": alpha, "experiment_name": name},
                          files={"file": ("upload.csv", csv_bytes, "text/csv")}, timeout=120)
        if r.status_code != 200:
            raise ValueError(r.json().get("detail", r.text))
        return r.json()
    import io
    return run_full_analysis(pd.read_csv(io.BytesIO(csv_bytes)),
                             ExperimentConfig(name=name, alpha=alpha, planned_days=None))


def sample_size(payload: dict, use_api: bool) -> dict:
    if use_api:
        r = requests.post(f"{API_URL}/sample-size", json=payload, timeout=TIMEOUT)
        if r.status_code != 200:
            raise ValueError(r.json().get("detail", r.text))
        return r.json()
    res = sample_size_proportions(payload["baseline_rate"], payload["mde_relative"], payload["alpha"],
                                  payload["power"], payload.get("ratio", 1.0))
    if payload.get("daily_traffic"):
        res["duration"] = estimate_duration_days(res["n_total"], payload["daily_traffic"],
                                                 payload.get("traffic_share", 1.0))
    return res
