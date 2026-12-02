# 🧪 A/B Testing Experimentation Platform

![CI](https://github.com/Ugoddy/AB-Testing-Experimentation/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED)
![AWS](https://img.shields.io/badge/AWS-EC2-FF9900)
![Databricks](https://img.shields.io/badge/Databricks-Spark%20%2B%20MLflow-E25A1C)

An end-to-end A/B testing project that goes from the **statistical analysis in a notebook** to a **tested Python
stats library**, a **FastAPI service**, an **interactive Streamlit dashboard**, **Docker**, **GitHub Actions CI/CD**,
**AWS** deployment and a scalable **Databricks (Spark + Delta + MLflow)** pipeline.

> **Business question:** Should an online store roll out its redesigned product page to all visitors?

![Dashboard overview](docs/images/dashboard_overview.png)

---

## 📌 Results at a glance

| | Control (A) | New page (B) | Change |
|---|---|---|---|
| Visitors | 50,229 | 49,771 | SRM check passed (p = 0.15) |
| **Conversion rate** | 11.67% | 12.48% | **+6.9%** (95% CI +3.4% to +10.6%), p < 0.001 |
| Bayesian P(B > A) | | | **> 99.9%** |
| Revenue per visitor | £7.02 | £7.51 | +7.0%, p < 0.001 |
| Average order value | £60.12 | £60.15 | no change (p = 0.97) |
| Page load (guardrail) | 1,321 ms | 1,353 ms | +2.4% (within +5% tolerance) |
| Bounce rate (guardrail) | 29.2% | 27.1% | −7.0% |

**Recommendation: ✅ SHIP.** The gain comes from *more buyers* rather than bigger baskets, and is concentrated on
**mobile (+15%, significant after Holm correction)**. Desktop and tablet are flat. That makes sense: the sticky
*Add to basket* button mostly helps on small screens.
Illustrative impact: ~**+39 orders/day ≈ £2,300/day** at current traffic (~4,800 visitors/day, £60 AOV).

> The dataset is **simulated** with known, planted effects ([`scripts/generate_data.py`](scripts/generate_data.py)).
> That means the analysis can be checked against the ground truth, and every planted effect falls inside the
> estimated 95% confidence intervals.

---

## 🧠 What the project covers

| Area | Techniques |
|---|---|
| **Design** | Sample size & power, minimum detectable effect, run length rounded up to whole weeks |
| **Validity** | Sample Ratio Mismatch (chi-square), randomisation balance checks, users exposed to both variants |
| **Frequentist** | Two-proportion z-test, Welch's t-test, bootstrap CI, delta-method CI for relative lift |
| **Bayesian** | Beta-Binomial posteriors, P(B > A), expected loss, credible intervals |
| **Variance reduction** | **CUPED** using pre-experiment spend |
| **Guardrails** | Page load time & bounce rate with tolerance thresholds |
| **Segments** | Heterogeneous effects with **Holm** and **Benjamini-Hochberg** corrections |
| **Sequential testing** | The peeking problem (A/A simulation: 6% → 26% false positives) and O'Brien-Fleming boundaries |
| **Decision** | Automated SHIP / DON'T SHIP / INCONCLUSIVE / INVALID logic with reasons |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[ab_test_data.csv] --> B[Notebook<br/>analysis & story]
    A --> C[abtest library<br/>src/abtest]
    C --> D[FastAPI<br/>:8000]
    D --> E[Streamlit dashboard<br/>:8501]
    C -. local fallback .-> E
    C --> F[Databricks<br/>Spark → Delta → MLflow]
    G[GitHub Actions<br/>tests + Docker build] --> H[Docker Compose on AWS EC2]
    D --> H
    E --> H
```

One stats library (`src/abtest`, unit-tested against SciPy) powers the notebook, the API, the dashboard and the
Databricks job, so every surface gives the same numbers.

---

## 📁 Project structure

```
AB-Testing-Experimentation/
├── notebooks/01_ab_test_analysis.ipynb   # full analysis story (executed, with charts)
├── src/abtest/                           # stats engine
│   ├── stats.py      # SRM, z-test, Welch, bootstrap, CUPED, Holm/BH, O'Brien-Fleming
│   ├── bayes.py      # Beta-Binomial
│   ├── power.py      # sample size, MDE, duration, power curve
│   └── analysis.py   # end-to-end report + ship decision
├── api/                                  # FastAPI service
├── dashboard/                            # Streamlit app (calls the API, falls back to local engine)
├── databricks/ab_test_databricks.py      # Spark aggregation + Delta tables + MLflow
├── deploy/aws/                           # EC2 guide + user-data script
├── tests/                                # 28 pytest tests (stats + API)
├── data/ab_test_data.csv                 # 100k simulated visitors
├── scripts/generate_data.py              # data simulator with planted effects
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

---

## 🚀 Run it

### Option 1: Docker (easiest)
```bash
git clone https://github.com/Ugoddy/AB-Testing-Experimentation.git
cd AB-Testing-Experimentation
docker compose up --build
```
* Dashboard → http://localhost:8501
* API docs → http://localhost:8000/docs

### Option 2: Python
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

uvicorn api.main:app --reload                           # terminal 1
streamlit run dashboard/app.py                          # terminal 2
pytest -v                                               # tests
```

---

## 🔌 API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Service status |
| POST | `/analyze/proportions` | Conversion test from counts (z-test + Bayesian + SRM) |
| POST | `/analyze/means` | Welch t-test from summary stats |
| POST | `/srm-check` | Sample Ratio Mismatch test |
| POST | `/sample-size` | Users and days needed for a test |
| GET | `/experiment/report` | Full report for the bundled experiment (`?section=primary`) |
| POST | `/analyze/upload` | Upload your own per-user CSV, get the full report |

```bash
curl -X POST http://localhost:8000/analyze/proportions \
  -H "Content-Type: application/json" \
  -d '{"control_users":50229,"control_conversions":5863,"treatment_users":49771,"treatment_conversions":6212}'
```

**Bring your own data:** any CSV with `group` (control/treatment or A/B) and `converted` (0/1) works. Optional
columns unlock more: `revenue`, `pre_period_spend` (CUPED), `timestamp` (time view), `device`/`country`/... (segments),
`page_load_ms`/`bounced` (guardrails). The popular Kaggle `ab_data.csv` works as-is.

---

## 📊 Dashboard

| Segments | Sequential monitoring |
|---|---|
| ![Segments](docs/images/dashboard_segments.png) | ![Over time](docs/images/dashboard_over_time.png) |
| **Bayesian** | **Test planner** |
| ![Bayesian](docs/images/dashboard_bayesian.png) | ![Planner](docs/images/dashboard_planner.png) |

---

## ☁️ Deployment

* **CI/CD:** every push runs the test suite, builds the Docker image and smoke-tests the live API container
  ([`ci.yml`](.github/workflows/ci.yml)).
* **AWS:** Docker Compose on an EC2 instance. See the step-by-step [AWS guide](deploy/aws/README.md).
* **Databricks:** [`ab_test_databricks.py`](databricks/ab_test_databricks.py) aggregates raw events with Spark
  (so it scales to billions of rows), runs the same `abtest` library on the aggregates, writes Delta tables
  (`ab_testing.experiment_summary`, `segment_results`, `daily_metrics`) and logs the readout to MLflow.

---

## 💡 Key takeaways

1. **Check validity first.** An SRM failure invalidates everything downstream.
2. **Don't peek.** Stopping the first time p < 0.05 raised the false-positive rate from ~5% to ~26% in an A/A simulation.
3. **Look beyond the average.** The +7% overall lift is really a +15% mobile effect.
4. **Guardrails matter.** A winning page that is much slower or drives bounces can still be a loss.
5. **Speak the business's language.** "99.9% chance B is better, near-zero risk" lands better than "p = 0.0001".

---

## 👤 Author

**Ugoddy**, Data Scientist · [GitHub](https://github.com/Ugoddy)
