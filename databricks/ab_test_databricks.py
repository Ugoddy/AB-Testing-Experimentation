# Databricks notebook source
# MAGIC %md
# MAGIC # A/B Testing at scale on Databricks
# MAGIC
# MAGIC **Pattern:** Spark does the heavy lifting (cleaning + aggregating millions of events into a few counts and sums),
# MAGIC then the same tested `abtest` Python library used by the API computes the statistics. Results are saved as
# MAGIC **Delta tables** and logged to **MLflow** so every experiment readout is reproducible and auditable.
# MAGIC
# MAGIC **Setup (once):**
# MAGIC 1. *Workspace → Create → Git folder* and paste `https://github.com/Ugoddy/AB-Testing-Experimentation`
# MAGIC 2. Open this notebook from the Git folder and *Run all* on Serverless compute
# MAGIC
# MAGIC The first cell creates the `workspace.default.ab_data` volume and copies `data/ab_test_data.csv`
# MAGIC from the Git folder into it if it is not there yet - no manual upload needed.

# COMMAND ----------

import json
import os
import sys

# Make the repo's src/ folder importable (works when this notebook lives inside the Git folder)
try:
    repo_root = os.path.dirname(os.getcwd()) if os.path.basename(os.getcwd()) == "databricks" else os.getcwd()
except Exception:  # noqa: BLE001
    repo_root = "."
sys.path.insert(0, os.path.join(repo_root, "src"))

from pyspark.sql import functions as F

from abtest import (beta_binomial_ab, cuped_ttest, holm_correction, srm_check, two_proportion_ztest,
                    welch_ttest_summary)

# ---- configuration (edit if you used different names) ----
CATALOG, SCHEMA = "workspace", "default"
DATA_PATH = os.getenv("AB_DATA_PATH", f"/Volumes/{CATALOG}/{SCHEMA}/ab_data/ab_test_data.csv")
EXPERIMENT_NAME = "product_page_redesign"
ALPHA = 0.05

# ---- one-time setup: create the volume and copy the CSV from the Git folder ----
if DATA_PATH.startswith("/Volumes/"):
    import shutil
    try:
        spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.ab_data")  # noqa: F821
        repo_csv = os.path.join(repo_root, "data", "ab_test_data.csv")
        if not os.path.exists(DATA_PATH) and os.path.exists(repo_csv):
            shutil.copy(repo_csv, DATA_PATH)
            print(f"Copied {repo_csv} -> {DATA_PATH}")
    except Exception as e:  # noqa: BLE001
        print("Setup skipped:", e)
print("Data path:", DATA_PATH)

# COMMAND ----------

# MAGIC %md ## 1. Load raw events with Spark

# COMMAND ----------

raw = (spark.read.option("header", True).option("inferSchema", True).csv(DATA_PATH)  # noqa: F821
       .withColumn("timestamp", F.to_timestamp("timestamp")))
print(f"rows: {raw.count():,}")
raw.printSchema()

# COMMAND ----------

# MAGIC %md ## 2. Data quality: remove users exposed to both variants, deduplicate

# COMMAND ----------

both = raw.groupBy("user_id").agg(F.countDistinct("group").alias("n_groups")).filter("n_groups > 1")
clean = (raw.join(both, "user_id", "left_anti")
            .dropDuplicates(["user_id"])
            .withColumn("group", F.lower(F.trim("group"))))
dq = {"raw_rows": raw.count(), "users_in_both_groups": both.count(), "clean_users": clean.count()}
print(dq)
clean.createOrReplaceTempView("ab_clean")

# COMMAND ----------

# MAGIC %md ## 3. Aggregate in Spark (this is the part that scales to billions of rows)

# COMMAND ----------

by_group = spark.sql("""
    SELECT `group`,
           COUNT(*)                         AS users,
           SUM(converted)                   AS conversions,
           SUM(added_to_cart)               AS add_to_carts,
           AVG(revenue)                     AS revenue_mean,
           STDDEV_SAMP(revenue)             AS revenue_std,
           AVG(page_load_ms)                AS load_mean,
           STDDEV_SAMP(page_load_ms)        AS load_std,
           SUM(bounced)                     AS bounces
    FROM ab_clean GROUP BY `group` ORDER BY `group`
""")  # noqa: F821
by_group_pd = by_group.toPandas().set_index("group")
by_group_pd

# COMMAND ----------

by_segment = (clean.groupBy("device", "group")
                   .agg(F.count("*").alias("users"), F.sum("converted").alias("conversions"))
                   .toPandas())
daily = (clean.groupBy(F.to_date("timestamp").alias("date"), "group")
              .agg(F.count("*").alias("users"), F.sum("converted").alias("conversions"))
              .orderBy("date").toPandas())

# CUPED only needs a handful of sums per group - computed in Spark, no per-user data leaves the cluster
cuped_stats = clean.groupBy("group").agg(
    F.count("*").alias("n"), F.avg("revenue").alias("y_mean"), F.avg("pre_period_spend").alias("x_mean"),
    F.var_samp("revenue").alias("y_var"), F.var_samp("pre_period_spend").alias("x_var"),
    F.covar_samp("revenue", "pre_period_spend").alias("xy_cov")).toPandas().set_index("group")
overall_cov = clean.agg(F.covar_samp("revenue", "pre_period_spend").alias("c"),
                        F.var_samp("pre_period_spend").alias("v"),
                        F.avg("pre_period_spend").alias("x_mean")).first()

# COMMAND ----------

# MAGIC %md ## 4. Statistics with the shared `abtest` library

# COMMAND ----------

c, t = by_group_pd.loc["control"], by_group_pd.loc["treatment"]
n_c, n_t = int(c.users), int(t.users)

srm = srm_check(n_c, n_t)
primary = two_proportion_ztest(int(c.conversions), n_c, int(t.conversions), n_t, ALPHA)
bayes = beta_binomial_ab(int(c.conversions), n_c, int(t.conversions), n_t)
rpu = welch_ttest_summary(c.revenue_mean, c.revenue_std, n_c, t.revenue_mean, t.revenue_std, n_t, ALPHA)
load = welch_ttest_summary(c.load_mean, c.load_std, n_c, t.load_mean, t.load_std, n_t, ALPHA)

# CUPED from aggregates: Var(y - theta*x) = Var(y) + theta^2 Var(x) - 2 theta Cov(x, y)
theta = overall_cov["c"] / overall_cov["v"]
adj = {}
for g in ["control", "treatment"]:
    s = cuped_stats.loc[g]
    adj[g] = {"mean": s.y_mean - theta * (s.x_mean - overall_cov["x_mean"]),
              "std": (s.y_var + theta**2 * s.x_var - 2 * theta * s.xy_cov) ** 0.5, "n": int(s.n)}
rpu_cuped = welch_ttest_summary(adj["control"]["mean"], adj["control"]["std"], adj["control"]["n"],
                                adj["treatment"]["mean"], adj["treatment"]["std"], adj["treatment"]["n"], ALPHA)

seg_rows = []
for dev, sub in by_segment.groupby("device"):
    sc, st = sub.set_index("group").loc["control"], sub.set_index("group").loc["treatment"]
    r = two_proportion_ztest(int(sc.conversions), int(sc.users), int(st.conversions), int(st.users), ALPHA)
    seg_rows.append({"device": dev, **r})
for r, p_adj in zip(seg_rows, holm_correction([r["p_value"] for r in seg_rows])):
    r["p_holm"] = p_adj

if srm["srm_detected"]:
    decision = "INVALID - INVESTIGATE"
elif primary["significant"] and primary["rel_lift"] > 0 and load["rel_lift"] <= 0.05:
    decision = "SHIP"
elif primary["significant"] and primary["rel_lift"] < 0:
    decision = "DON'T SHIP"
else:
    decision = "INCONCLUSIVE"

print(f"SRM p = {srm['p_value']:.3f}")
print(f"Conversion  A {primary['control_rate']:.3%}  B {primary['treatment_rate']:.3%}  "
      f"lift {primary['rel_lift']:+.2%} (CI {primary['rel_ci_low']:+.2%} to {primary['rel_ci_high']:+.2%}), "
      f"p = {primary['p_value']:.5f}")
print(f"P(B > A) = {bayes['prob_treatment_better']:.4f}")
print(f"Revenue/user lift {rpu['rel_lift']:+.2%} (p = {rpu['p_value']:.4f}); "
      f"CUPED p = {rpu_cuped['p_value']:.4f}")
print(f"Page load change {load['rel_lift']:+.2%}")
for r in seg_rows:
    print(f"  {r['device']:<8} lift {r['rel_lift']:+.2%}  Holm p = {r['p_holm']:.4f}")
print("DECISION:", decision)

# COMMAND ----------

# MAGIC %md ## 5. Save results as Delta tables

# COMMAND ----------

import pandas as pd  # noqa: E402

run_ts = pd.Timestamp.now("UTC").isoformat()
summary_pd = pd.DataFrame([{
    "experiment": EXPERIMENT_NAME, "run_ts": run_ts, "n_control": n_c, "n_treatment": n_t,
    "srm_p_value": srm["p_value"], "control_rate": primary["control_rate"],
    "treatment_rate": primary["treatment_rate"], "rel_lift": primary["rel_lift"],
    "rel_ci_low": primary["rel_ci_low"], "rel_ci_high": primary["rel_ci_high"], "p_value": primary["p_value"],
    "prob_treatment_better": bayes["prob_treatment_better"], "rpu_rel_lift": rpu["rel_lift"],
    "page_load_rel_change": load["rel_lift"], "decision": decision}])
segments_pd = pd.DataFrame(seg_rows)[["device", "control_rate", "treatment_rate", "rel_lift", "p_value", "p_holm"]]
segments_pd.insert(0, "experiment", EXPERIMENT_NAME)
daily_pd = daily.assign(experiment=EXPERIMENT_NAME, date=lambda d: d.date.astype(str))

try:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.ab_testing")  # noqa: F821
    target = f"{CATALOG}.ab_testing"
except Exception:  # noqa: BLE001  (local Spark has no catalog)
    target = None

if target:
    spark.createDataFrame(summary_pd).write.mode("append").saveAsTable(f"{target}.experiment_summary")  # noqa: F821
    spark.createDataFrame(segments_pd).write.mode("overwrite").saveAsTable(f"{target}.segment_results")  # noqa: F821
    spark.createDataFrame(daily_pd).write.mode("overwrite").saveAsTable(f"{target}.daily_metrics")  # noqa: F821
    display(spark.table(f"{target}.experiment_summary"))  # noqa: F821
else:
    print(summary_pd.T)

# COMMAND ----------

# MAGIC %md ## 6. Log the readout to MLflow (experiment tracking / audit trail)

# COMMAND ----------

try:
    import mlflow

    with mlflow.start_run(run_name=f"{EXPERIMENT_NAME}_readout"):
        mlflow.log_params({"experiment": EXPERIMENT_NAME, "alpha": ALPHA, "n_control": n_c, "n_treatment": n_t})
        mlflow.log_metrics({"rel_lift": primary["rel_lift"], "p_value": primary["p_value"],
                            "rel_ci_low": primary["rel_ci_low"], "rel_ci_high": primary["rel_ci_high"],
                            "prob_treatment_better": bayes["prob_treatment_better"],
                            "srm_p_value": srm["p_value"], "rpu_rel_lift": rpu["rel_lift"]})
        mlflow.set_tag("decision", decision)
        mlflow.log_dict({"primary": primary, "bayesian": bayes, "srm": srm, "segments": seg_rows,
                         "data_quality": dq, "decision": decision}, "readout.json")
    print("Logged to MLflow")
except ImportError:
    print("mlflow not installed - skipping (it is pre-installed on Databricks)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Next steps
# MAGIC * Schedule this notebook as a **Databricks Job** (daily) so the readout refreshes while the test runs
# MAGIC * Build a **Databricks SQL dashboard** on `ab_testing.daily_metrics` and `ab_testing.segment_results`
# MAGIC * For real event streams, replace the CSV read with a Delta table fed by Auto Loader
