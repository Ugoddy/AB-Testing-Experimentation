"""API tests using FastAPI's TestClient (no server needed)."""
import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_proportions_endpoint():
    payload = {"control_users": 10000, "control_conversions": 1000,
               "treatment_users": 10000, "treatment_conversions": 1120}
    r = client.post("/analyze/proportions", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["frequentist"]["significant"] is True
    assert 0.9 < body["bayesian"]["prob_treatment_better"] <= 1


def test_proportions_validation_error():
    payload = {"control_users": 100, "control_conversions": 200, "treatment_users": 100, "treatment_conversions": 5}
    assert client.post("/analyze/proportions", json=payload).status_code == 422


def test_means_endpoint():
    payload = {"control_mean": 7.0, "control_std": 24, "control_users": 50000,
               "treatment_mean": 7.5, "treatment_std": 25, "treatment_users": 50000}
    r = client.post("/analyze/means", json=payload)
    assert r.status_code == 200 and "p_value" in r.json()


def test_srm_endpoint():
    r = client.post("/srm-check", json={"control_users": 5000, "treatment_users": 5600})
    assert r.json()["srm_detected"] is True


def test_sample_size_endpoint_with_duration():
    r = client.post("/sample-size", json={"baseline_rate": 0.1, "mde_relative": 0.1, "daily_traffic": 2000})
    body = r.json()
    assert r.status_code == 200 and body["duration"]["recommended_days"] % 7 == 0


def test_sample_size_bad_input():
    r = client.post("/sample-size", json={"baseline_rate": 0.9, "mde_relative": 0.5})
    assert r.status_code == 422


def test_bundled_report():
    r = client.get("/experiment/report")
    assert r.status_code == 200
    body = r.json()
    assert body["decision"]["decision"] in {"SHIP", "DON'T SHIP", "INCONCLUSIVE", "INVALID - INVESTIGATE"}
    assert client.get("/experiment/report", params={"section": "primary"}).json()["metric"] == "converted"
    assert client.get("/experiment/report", params={"section": "nope"}).status_code == 404


def test_upload_endpoint():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"group": rng.choice(["control", "treatment"], n), "converted": rng.integers(0, 2, n)})
    buf = io.BytesIO(df.to_csv(index=False).encode())
    r = client.post("/analyze/upload", files={"file": ("exp.csv", buf, "text/csv")})
    assert r.status_code == 200
    assert r.json()["n_users"] == n


def test_upload_missing_columns():
    buf = io.BytesIO(b"a,b\n1,2\n")
    r = client.post("/analyze/upload", files={"file": ("bad.csv", buf, "text/csv")})
    assert r.status_code == 422
