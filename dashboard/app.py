"""
A/B Testing Experimentation Dashboard (Streamlit)

Run locally:  streamlit run dashboard/app.py
Set API_URL to point at the FastAPI service (default http://127.0.0.1:8000);
if the API is not reachable the dashboard runs the stats engine locally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import api_client as api

st.set_page_config(page_title="A/B Testing Dashboard", page_icon="🧪", layout="wide")

A_COL, B_COL, GOOD, BAD, WARN, MUTED = "#94A3B8", "#2563EB", "#16A34A", "#DC2626", "#D97706", "#64748B"
PLOT = dict(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), font=dict(size=13))

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.kpi {border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px; background:#FFFFFF; min-height:118px;}
.kpi .label {color:#64748B; font-size:0.80rem; text-transform:uppercase; letter-spacing:.04em;}
.kpi .value {font-size:1.65rem; font-weight:700; color:#0F172A; line-height:1.3;}
.kpi .sub {color:#64748B; font-size:0.82rem;}
.banner {border-radius:12px; padding:16px 20px; color:white; margin-bottom:6px;}
.banner h3 {margin:0; color:white;}
.banner p {margin:4px 0 0 0; opacity:.95;}
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def pct(x, d=2, sign=False):
    return "–" if x is None else (f"{x:+.{d}%}" if sign else f"{x:.{d}%}")


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🧪 Experiment")
use_api = api.api_available()
st.sidebar.caption(f"Engine: **{'FastAPI · ' + api.API_URL if use_api else 'local library (API offline)'}**")

source = st.sidebar.radio("Data source", ["Product page redesign (sample)", "Upload your own CSV"])
alpha = st.sidebar.select_slider("Significance level (α)", options=[0.01, 0.05, 0.10], value=0.05)


@st.cache_data(show_spinner="Analysing experiment…")
def load_bundled(use_api_: bool):
    return api.bundled_report(use_api_)


@st.cache_data(show_spinner="Analysing your upload…")
def load_upload(data: bytes, name: str, a: float, use_api_: bool):
    return api.upload_report(data, name, a, use_api_)


report = None
if source.startswith("Product"):
    report = load_bundled(use_api)
    if alpha != 0.05:
        st.sidebar.info("The sample report is pre-computed at α = 0.05. Upload a CSV to analyse at another α.")
else:
    st.sidebar.markdown("CSV needs **group** (control/treatment or A/B) and **converted** (0/1). Optional: "
                        "`user_id`, `timestamp`, `revenue`, `added_to_cart`, `pre_period_spend`, `page_load_ms`, "
                        "`bounced`, `device`, `traffic_source`, `user_type`, `country`.")
    up = st.sidebar.file_uploader("Experiment CSV", type="csv")
    name = st.sidebar.text_input("Experiment name", "My experiment")
    if up is not None:
        try:
            report = load_upload(up.getvalue(), name, alpha, use_api)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not analyse file: {e}")

st.sidebar.divider()
st.sidebar.markdown("[GitHub repo](https://github.com/Ugoddy/AB-Testing-Experimentation) · "
                    f"[API docs]({api.API_URL}/docs)")

st.title("A/B Testing Experimentation Dashboard")

if report is None:
    st.info("Upload a CSV in the sidebar to analyse your own experiment, or switch back to the sample experiment.")
    tab_plan = st.tabs(["🧮 Test planner"])[0]
    report_ready = False
else:
    report_ready = True

if report_ready:
    p, srm, bay, dec = report["primary"], report["srm"], report["bayesian"], report["decision"]
    period = f" · {report['start']} → {report['end']} ({report['days']} days)" if "start" in report else ""
    st.caption(f"**{report['experiment']}** · {report['n_users']:,} users{period}")

    colour = {"SHIP": GOOD, "DON'T SHIP": BAD, "INCONCLUSIVE": WARN}.get(dec["decision"], BAD)
    icon = {"SHIP": "✅", "DON'T SHIP": "⛔", "INCONCLUSIVE": "⚖️"}.get(dec["decision"], "🚨")
    st.markdown(f'<div class="banner" style="background:{colour}"><h3>{icon} Recommendation: {dec["decision"]}</h3>'
                f'<p>{"<br>".join(dec["reasons"])}</p></div>', unsafe_allow_html=True)

    c = st.columns(6)
    kpi(c[0], "Users A / B", f"{p['n_control']/1000:.1f}k·{p['n_treatment']/1000:.1f}k",
        "SRM ⚠️ detected" if srm["srm_detected"] else f"SRM ok (p = {srm['p_value']:.2f})")
    kpi(c[1], "Conversion A", pct(p["control_rate"]), "control")
    kpi(c[2], "Conversion B", pct(p["treatment_rate"]), "treatment")
    kpi(c[3], "Relative lift", pct(p["rel_lift"], sign=True),
        f"95% CI {pct(p['rel_ci_low'], 1, True)} → {pct(p['rel_ci_high'], 1, True)}")
    kpi(c[4], "p-value", f"{p['p_value']:.4f}" if p["p_value"] >= 1e-4 else "< 0.0001",
        "significant" if p["significant"] else "not significant")
    pb = bay["prob_treatment_better"]
    kpi(c[5], "P(B beats A)", "> 99.9%" if pb > 0.999 else pct(pb, 1), "Bayesian")
    st.write("")

    tabs = st.tabs(["📊 Overview", "🎲 Bayesian", "💷 Revenue & CUPED", "🛡️ Guardrails", "🔍 Segments",
                    "📈 Over time", "🧮 Test planner", "📄 Report JSON"])
    tab_plan = tabs[6]

    # ------------------------------------------------------------------ overview
    with tabs[0]:
        l, r = st.columns(2)
        fig = go.Figure()
        for i, (lab, rate, n, col) in enumerate([("A · control", p["control_rate"], p["n_control"], A_COL),
                                                 ("B · treatment", p["treatment_rate"], p["n_treatment"], B_COL)]):
            se = np.sqrt(rate * (1 - rate) / n) * stats.norm.ppf(1 - p["alpha"] / 2)
            fig.add_trace(go.Bar(x=[lab], y=[rate * 100], marker_color=col, text=[f"{rate:.2%}"],
                                 textposition="inside", insidetextanchor="middle",
                                 textfont=dict(color="white", size=16), error_y=dict(type="data", array=[se * 100], thickness=2),
                                 showlegend=False))
        fig.update_layout(title="Conversion rate with 95% CI", yaxis_title="%", **PLOT, height=380)
        l.plotly_chart(fig, use_container_width=True)

        rows = [("Conversion", p)] + [(k.replace("_", " ").title(), v) for k, v in report.get("secondary", {}).items()]
        fig = go.Figure()
        for i, (lab, m) in enumerate(rows):
            if m.get("rel_lift") is None:
                continue
            col = GOOD if m["significant"] and m["rel_lift"] > 0 else BAD if m["significant"] else MUTED
            fig.add_trace(go.Scatter(x=[m["rel_lift"] * 100], y=[lab], mode="markers", marker=dict(size=13, color=col),
                                     error_x=dict(type="data", symmetric=False,
                                                  array=[(m["rel_ci_high"] - m["rel_lift"]) * 100],
                                                  arrayminus=[(m["rel_lift"] - m["rel_ci_low"]) * 100], thickness=2.5),
                                     showlegend=False,
                                     hovertemplate=f"{lab}<br>lift %{{x:.2f}}%<br>p = {m['p_value']:.4f}<extra></extra>"))
        fig.add_vline(x=0, line_dash="dash", line_color="black")
        fig.update_layout(title="Relative lift by metric (95% CI)", xaxis_title="% change vs control", **PLOT, height=380)
        r.plotly_chart(fig, use_container_width=True)

        pw = report.get("power", {})
        if pw:
            st.info(f"**Design check:** with {pw['n_per_group']:,} users per group this test could reliably detect a "
                    f"relative lift of **{pw['mde_relative']:.1%}** or bigger (80% power, α = {p['alpha']}).")

    # ------------------------------------------------------------------ bayesian
    with tabs[1]:
        pc, pt = bay["posterior_control"], bay["posterior_treatment"]
        lo = min(stats.beta.ppf(0.0005, pc["alpha"], pc["beta"]), stats.beta.ppf(0.0005, pt["alpha"], pt["beta"]))
        hi = max(stats.beta.ppf(0.9995, pc["alpha"], pc["beta"]), stats.beta.ppf(0.9995, pt["alpha"], pt["beta"]))
        xs = np.linspace(lo, hi, 400)
        fig = go.Figure()
        for lab, post, col in [("A · control", pc, A_COL), ("B · treatment", pt, B_COL)]:
            fig.add_trace(go.Scatter(x=xs * 100, y=stats.beta.pdf(xs, post["alpha"], post["beta"]), name=lab,
                                     fill="tozeroy", line=dict(color=col, width=2)))
        fig.update_layout(title="Posterior distribution of conversion rate", xaxis_title="Conversion rate (%)",
                          yaxis_title="Density", **PLOT, height=400)
        st.plotly_chart(fig, use_container_width=True)
        c = st.columns(4)
        kpi(c[0], "P(B beats A)", "> 99.9%" if pb > 0.999 else pct(pb, 1))
        kpi(c[1], "Expected lift", pct(bay["rel_lift_mean"], sign=True))
        kpi(c[2], "95% credible interval", f"{pct(bay['rel_lift_ci_low'],1,True)} → {pct(bay['rel_lift_ci_high'],1,True)}")
        el = bay["expected_loss_treatment"] * 100
        kpi(c[3], "Risk if we ship B", f"{el:.4f} pp" if el >= 1e-4 else "< 0.0001 pp", "expected conversion lost")
        st.caption("Beta(1,1) prior. *Expected loss* = average conversion we would give up if we pick B and B is "
                   "actually worse. A common rule: ship when it is below a tiny threshold (e.g. 0.01 pp).")

    # ------------------------------------------------------------------ revenue
    with tabs[2]:
        sec = report.get("secondary", {})
        if "revenue_per_user" not in sec:
            st.info("No `revenue` column in this dataset.")
        else:
            rpu = sec["revenue_per_user"]
            c = st.columns(4)
            kpi(c[0], "Revenue / visitor A", f"£{rpu['control_mean']:.2f}")
            kpi(c[1], "Revenue / visitor B", f"£{rpu['treatment_mean']:.2f}", f"{pct(rpu['rel_lift'], sign=True)} · p = {rpu['p_value']:.4f}")
            if "avg_order_value" in sec:
                aov = sec["avg_order_value"]
                kpi(c[2], "Avg order value A / B", f"£{aov['control_mean']:.0f} / £{aov['treatment_mean']:.0f}",
                    f"p = {aov['p_value']:.2f}")
            if "added_to_cart" in sec:
                atc = sec["added_to_cart"]
                kpi(c[3], "Add-to-basket A / B", f"{atc['control_rate']:.1%} / {atc['treatment_rate']:.1%}",
                    pct(atc["rel_lift"], sign=True))
            st.write("")
            if "cuped" in report:
                cu = report["cuped"]
                st.subheader("CUPED variance reduction")
                st.markdown(f"Using each visitor's **pre-experiment spend** as a covariate removed "
                            f"**{cu['variance_reduction']:.1%}** of the variance in revenue (θ = {cu['theta']:.3f}).")
                fig = go.Figure()
                for lab, m, col in [("Raw", cu["raw"], A_COL), ("CUPED", cu["cuped"], B_COL)]:
                    fig.add_trace(go.Scatter(x=[m["abs_diff"]], y=[lab], mode="markers", marker=dict(size=13, color=col),
                                             error_x=dict(type="data", symmetric=False, array=[m["abs_ci_high"] - m["abs_diff"]],
                                                          arrayminus=[m["abs_diff"] - m["abs_ci_low"]], thickness=3),
                                             showlegend=False))
                fig.add_vline(x=0, line_dash="dash")
                fig.update_layout(title="Revenue per visitor difference (B − A), 95% CI", xaxis_title="£",
                                  **PLOT, height=260)
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"CI width £{cu['ci_width_raw']:.3f} → £{cu['ci_width_cuped']:.3f} · "
                           f"p-value {cu['raw']['p_value']:.4f} → {cu['cuped']['p_value']:.4f}")

    # ------------------------------------------------------------------ guardrails
    with tabs[3]:
        g = report.get("guardrails", {})
        if not g:
            st.info("No guardrail columns (`page_load_ms`, `bounced`) in this dataset.")
        for name_, m in g.items():
            ok = not m["breached"]
            a_val = m.get("control_mean", m.get("control_rate"))
            b_val = m.get("treatment_mean", m.get("treatment_rate"))
            fmt = (lambda v: f"{v:,.0f} ms") if "ms" in name_ else (lambda v: f"{v:.2%}")
            c = st.columns([2, 2, 2, 3])
            kpi(c[0], name_.replace("_", " ") + " · B", fmt(b_val), f"A: {fmt(a_val)}")
            kpi(c[1], "Relative change", pct(m["rel_lift"], sign=True),
                f"95% CI {pct(m['rel_ci_low'],1,True)} to {pct(m['rel_ci_high'],1,True)}")
            kpi(c[2], "Tolerance", f"≤ {m['tolerance_rel']:+.0%}", "lower is better")
            c[3].markdown(f'<div class="banner" style="background:{GOOD if ok else BAD}"><h3>'
                          f'{"✅ Within tolerance" if ok else "⛔ Breached"}</h3></div>', unsafe_allow_html=True)
            st.write("")

    # ------------------------------------------------------------------ segments
    with tabs[4]:
        segs = report.get("segments", {})
        if not segs:
            st.info("No segment columns in this dataset.")
        else:
            dim = st.selectbox("Break down by", list(segs.keys()))
            sd = pd.DataFrame(segs[dim]).sort_values("rel_lift")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=sd.rel_lift * 100, y=sd.value, mode="markers",
                marker=dict(size=np.clip(sd.users / sd.users.max() * 26, 9, 26),
                            color=[GOOD if s and l > 0 else BAD if s else MUTED for s, l in zip(sd.significant_holm, sd.rel_lift)]),
                error_x=dict(type="data", symmetric=False, array=(sd.rel_ci_high - sd.rel_lift) * 100,
                             arrayminus=(sd.rel_lift - sd.rel_ci_low) * 100, thickness=2),
                customdata=np.stack([sd.users, sd.p_value, sd.p_holm], axis=1),
                hovertemplate="%{y}<br>lift %{x:.2f}%<br>users %{customdata[0]:,}<br>p %{customdata[1]:.4f}"
                              "<br>Holm p %{customdata[2]:.4f}<extra></extra>"))
            fig.add_vline(x=0, line_dash="dash", line_color="black")
            fig.add_vline(x=p["rel_lift"] * 100, line_dash="dot", line_color=B_COL, annotation_text="overall")
            fig.update_layout(title=f"Conversion lift by {dim} (95% CI; green = significant after Holm correction)",
                              xaxis_title="Relative lift (%)", **PLOT, height=120 + 55 * len(sd))
            st.plotly_chart(fig, use_container_width=True)
            show = sd[["value", "users", "control_rate", "treatment_rate", "rel_lift", "p_value", "p_holm", "p_bh"]].copy()
            st.dataframe(show.sort_values("p_value").style.format({
                "users": "{:,}", "control_rate": "{:.2%}", "treatment_rate": "{:.2%}", "rel_lift": "{:+.2%}",
                "p_value": "{:.4f}", "p_holm": "{:.4f}", "p_bh": "{:.4f}"}), use_container_width=True, hide_index=True)
            st.caption("Testing many segments inflates false positives, so p-values are adjusted with Holm "
                       "(family-wise error) and Benjamini-Hochberg (false discovery rate).")

    # ------------------------------------------------------------------ over time
    with tabs[5]:
        daily = report.get("daily")
        if not daily:
            st.info("No `timestamp` column, so no time view.")
        else:
            dd = pd.DataFrame(daily)
            l, r = st.columns(2)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dd.day, y=dd.z_stat, name="cumulative z", mode="lines+markers",
                                     line=dict(color=B_COL, width=3)))
            fig.add_trace(go.Scatter(x=dd.day, y=[stats.norm.ppf(1 - p["alpha"] / 2)] * len(dd), name="naive threshold",
                                     line=dict(color=MUTED, dash="dash")))
            fig.add_trace(go.Scatter(x=dd.day, y=dd.obf_boundary.clip(upper=8), name="O'Brien-Fleming boundary",
                                     line=dict(color=BAD, width=2)))
            fig.update_layout(title="Sequential monitoring: when could we safely stop?", xaxis_title="Day",
                              yaxis_title="z", **PLOT, height=400, legend=dict(orientation="h", y=-0.2))
            l.plotly_chart(fig, use_container_width=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(dd.day) + list(dd.day[::-1]),
                                     y=list(dd.rel_ci_high * 100) + list(dd.rel_ci_low[::-1] * 100),
                                     fill="toself", fillcolor="rgba(37,99,235,0.15)", line=dict(width=0), name="95% CI"))
            fig.add_trace(go.Scatter(x=dd.day, y=dd.rel_lift * 100, name="cumulative lift", line=dict(color=B_COL, width=3)))
            fig.add_hline(y=0, line_dash="dash")
            fig.update_layout(title="Cumulative relative lift (%)", xaxis_title="Day", **PLOT, height=400,
                              legend=dict(orientation="h", y=-0.2))
            r.plotly_chart(fig, use_container_width=True)
            naive = dd[dd.z_stat.abs() > stats.norm.ppf(1 - p["alpha"] / 2)]
            obf = dd[dd.z_stat.abs() > dd.obf_boundary]
            st.markdown(
                f"- Naive daily peeking would have declared a winner on **day {int(naive.day.iloc[0]) if len(naive) else '–'}**.\n"
                f"- The O'Brien-Fleming boundary (which keeps the false-positive rate at {p['alpha']:.0%}) is first "
                f"crossed on **day {int(obf.day.iloc[0]) if len(obf) else '–'}**.\n"
                "- Stopping the first time p < 0.05 when peeking every day pushes the real false-positive rate to "
                "~26% (see the A/A simulation in the notebook).")

    with tabs[7]:
        st.json(report, expanded=False)

# ------------------------------------------------------------------ planner (always available)
with tab_plan:
    st.subheader("Plan your next test")
    c = st.columns(3)
    base = c[0].number_input("Baseline conversion rate (%)", 0.1, 99.0, 11.5, 0.1) / 100
    mde = c[1].number_input("Minimum detectable effect (relative %)", 0.5, 100.0, 5.0, 0.5) / 100
    traffic = c[2].number_input("Daily eligible visitors", 100, 10_000_000, 4_800, 100)
    c = st.columns(3)
    pw_ = c[0].select_slider("Power", options=[0.7, 0.8, 0.85, 0.9, 0.95], value=0.8)
    a_ = c[1].select_slider("α", options=[0.01, 0.05, 0.10], value=0.05)
    share = c[2].slider("Share of traffic in test (%)", 10, 100, 100, 10) / 100
    try:
        res = api.sample_size({"baseline_rate": base, "mde_relative": mde, "alpha": a_, "power": pw_,
                               "daily_traffic": int(traffic), "traffic_share": share}, use_api)
        c = st.columns(4)
        kpi(c[0], "Users per group", f"{res['n_control']:,}")
        kpi(c[1], "Total users", f"{res['n_total']:,}")
        kpi(c[2], "Days needed", f"{res['duration']['days_needed']}")
        kpi(c[3], "Recommended run", f"{res['duration']['recommended_weeks']} week(s)", "whole weeks for seasonality")
        lifts = np.linspace(0.0, mde * 2.5, 80)
        se_n = res["n_control"]
        powers = []
        for lf in lifts:
            p2 = base * (1 + lf)
            if p2 >= 1:
                break
            se = np.sqrt(base * (1 - base) / se_n + p2 * (1 - p2) / se_n)
            z = stats.norm.ppf(1 - a_ / 2)
            powers.append(stats.norm.cdf(abs(p2 - base) / se - z))
        fig = go.Figure(go.Scatter(x=lifts[: len(powers)] * 100, y=powers, line=dict(color=B_COL, width=3)))
        fig.add_hline(y=pw_, line_dash="dash", line_color=MUTED)
        fig.add_vline(x=mde * 100, line_dash="dash", line_color=MUTED)
        fig.update_layout(title="Power curve at this sample size", xaxis_title="True relative lift (%)",
                          yaxis_title="Power", yaxis_range=[0, 1.02], **PLOT, height=360)
        st.plotly_chart(fig, use_container_width=True)
    except ValueError as e:
        st.error(str(e))
