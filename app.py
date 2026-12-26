# Predictive Maintenance — StatWise AI
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from src import engine
from statwise_theme import (NAVY, ORANGE, PALETTE, apply_skin, footer, kpi_row,
                            note, style_fig)

apply_skin("Predictive Maintenance — Early Warning System", "🔧")
st.title("🔧 Predictive Maintenance — Failure & Early-Warning Dashboard")
st.caption("Anticipating equipment failure from daily sensor telemetry — "
           "next-day failure prediction plus a 10-day early-warning system.")

EXAMPLE_PATH = Path(__file__).parent / "data" / "machinedata.csv"
HORIZON = 10


# ---------------- data source --------------------------------
def load_data():
    if st.session_state.get("df") is not None:
        return st.session_state.df, "your uploaded file"
    return engine.validate(pd.read_csv(EXAMPLE_PATH)), "the bundled example dataset (75 machines)"


with st.sidebar:
    st.subheader("Data source")
    src = st.radio("Choose", ["Example dataset", "Upload my own data"], horizontal=True)
    if src == "Upload my own data":
        up = st.file_uploader("CSV or Excel with the required columns", type=["csv", "xlsx"])
        if up is not None:
            try:
                df_up = engine.validate(engine.read_any(up, up.name))
                st.session_state.df = df_up
                st.success(f"Loaded {len(df_up):,} rows.")
            except engine.DataError as e:
                st.session_state.df = None
                st.error(str(e), icon="⚠️")
        if st.button("↩ Back to example data"):
            st.session_state.df = None
            st.rerun()
    if st.session_state.get("df") is None:
        st.download_button("⬇ Download data template (CSV)", engine.template_csv(),
                           "predictive_maintenance_template.csv", "text/csv")
    st.divider()
    st.caption("Every tab recomputes from the active dataset. "
               "Nothing you upload leaves this session.")

df, source_label = load_data()
H = engine.targets(df, HORIZON)
FE = engine.add_features(H)
eng = {c: c for c in engine.FEATURES}
FE = FE.rename(columns=eng)

# ---------------- tabs ---------------------------------------
t1, t2, t3, t4, t5 = st.tabs(["📊 Overview & quality", "🔍 Sensor analytics",
                              "⏭ Next-day failure model", "⚠️ 10-day early warning",
                              "📖 Data structure"])

# ---------- Tab 1: overview
with t1:
    n_machines = df["machine_id"].nunique()
    n_fail = int(df["failure"].sum())
    fail_rate = df["failure"].mean()
    n_days = int(df["day"].max())
    kpi_row([("Machines", f"{n_machines}", "tracked devices"),
             ("Observations", f"{len(df):,}", "machine-day records"),
             ("Failures", f"{n_fail:,}", f"{fail_rate:.2%} of all days"),
             ("Time span", f"{n_days} days", "per-machine monitoring window")])
    note(f"Active dataset: <b>{source_label}</b>. All models below are trained live on this data — "
         "no precomputed results are shown.", warn=source_label != "the bundled example dataset (75 machines)")

    c1, c2 = st.columns([2, 1])
    with c1:
        daily = df.groupby("day")["failure"].mean().reset_index()
        fig = px.area(daily, x="day", y="failure",
                      labels={"day": "Day", "failure": "Failure rate"},
                      color_discrete_sequence=[NAVY])
        fig.update_traces(hovertemplate="Day %{x}: %{y:.2%}")
        st.plotly_chart(style_fig(fig, 300, legend_h=False), use_container_width=True)
        st.caption("Daily failure rate across the whole fleet — spikes hint at wear-out phases.")
    with c2:
        miss = df[engine.REQUIRED].isna().mean().round(4) * 100
        fig2 = px.bar(x=miss.index, y=miss.values, labels={"x": "Column", "y": "% missing"},
                      color_discrete_sequence=[ORANGE])
        st.plotly_chart(style_fig(fig2, 300, legend_h=False), use_container_width=True)
        st.caption("Data quality: missing values per required column.")
    st.dataframe(df.head(200), use_container_width=True, height=260)
    st.caption("Preview of the first 200 rows of the active dataset.")

# ---------- Tab 2: sensor analytics
with t2:
    st.subheader("How do sensors behave before a failure?")
    note("Distributions of each sensor split by whether a failure occurred that day. "
         "Clear separation = the sensor carries predictive signal.")
    sensor_sel = st.selectbox("Sensor", engine.SENSORS)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(FE, x=sensor_sel, color=FE["failure"].astype(str), nbins=50,
                           color_discrete_sequence=[NAVY, ORANGE],
                           labels={"color": "Failure"})
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        corr = FE[engine.SENSORS + ["failed_before", "sensor_stress", "failure"]].corr()
        fig2 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(style_fig(fig2, 380, legend_h=False), use_container_width=True)
    with st.expander("Rolling sensor profile for one machine"):
        m = st.selectbox("Machine", sorted(df["machine_id"].unique()),
                         index=0, key="m_select")
        one = FE[FE["machine_id"] == m]
        fig3 = go.Figure()
        for i, s in enumerate(engine.SENSORS):
            fig3.add_scatter(x=one["day"], y=one[s], name=s,
                             line=dict(color=PALETTE[i % len(PALETTE)]))
        fails = one[one["failure"].eq(1)]["day"]
        for d in fails:
            fig3.add_vline(x=d, line_width=1, line_dash="dash", line_color=ORANGE,
                           opacity=0.6)
        st.plotly_chart(style_fig(fig3, 380), use_container_width=True)
        st.caption("Dashed orange lines mark failure days for this machine.")

# ---------- Tab 3: next-day model
with t3:
    st.subheader("Model 1 — will a failure occur tomorrow (t+1)?")
    note("Features use only information available up to day t (rolling means/standard deviations, "
         "failure history); the target is the failure flag on day t+1. Train/test split is "
         "<b>chronological</b>: the model is always evaluated on days after its training window — "
         "this avoids the autocorrelation trap of random splits in longitudinal data.")
    if st.button("Train / retrain model", type="primary"):
        st.session_state.pop("model1", None)

    fp = f"{len(df)}-{int(df['day'].max())}-{int(df['failure'].sum())}"  # cache key: new upload → new key

    @st.cache_resource(show_spinner="Training on the active dataset…")
    def fit_model1(_df, _fp):
        return engine.train(_df, "y_next_day")
    res = fit_model1(FE.dropna(subset=engine.FEATURES + ["y_next_day"]), fp)
    m_te, m_b = res["test"], res["baseline"]
    kpi_row([("ROC-AUC", f"{m_te['roc_auc']:.3f}", f"random = 0.5, 1.0 is perfect"),
             ("Recall", f"{m_te['recall']:.1%}", f"of next-day failures caught"),
             ("Precision", f"{m_te['precision']:.1%}", "share of alerts that were real"),
             ("F1-score", f"{m_te['f1']:.3f}", "balance of precision & recall")])
    c1, c2 = st.columns(2)
    with c1:
        cm = m_te["confusion"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual"),
                        x=["No failure", "Failure"], y=["No failure", "Failure"])
        st.plotly_chart(style_fig(fig, 320, legend_h=False), use_container_width=True)
        st.caption(f"Confusion matrix on the {res['n_test']:,} held-out machine-days "
                   f"({res['n_train']:,} training rows).")
    with c2:
        imp = res["importance"].sort_values()[-10:]
        fig2 = px.bar(x=imp.values, y=imp.index, orientation="h",
                      labels={"x": "Importance", "y": ""}, color_discrete_sequence=[NAVY])
        st.plotly_chart(style_fig(fig2, 320, legend_h=False), use_container_width=True)
        st.caption("Top-10 features — rolling sensor statistics dominate the raw readings.")
    st.markdown(f"**Baseline comparison:** a plain logistic regression reaches "
                f"ROC-AUC {m_b['roc_auc']:.3f} on the same split — "
                f"the random forest {'adds' if m_te['roc_auc'] > m_b['roc_auc'] else 'does not add'} "
                f"material lift. {note if False else ''}")

# ---------- Tab 4: early warning
with t4:
    st.subheader(f"Model 2 — early warning: failure within the next {HORIZON} days?")
    note("The target changes from 'failure tomorrow' to 'at least one failure in the next "
         f"{HORIZON} days'. This gives maintenance teams a {HORIZON}-day planning window — "
         "the bonus challenge of the use case.")
    @st.cache_resource(show_spinner="Training early-warning model…")
    def fit_model2(_df, _fp):
        return engine.train(_df, f"y_next_{HORIZON}")
    res2 = fit_model2(FE.dropna(subset=engine.FEATURES + [f"y_next_{HORIZON}"]), fp)
    m2 = res2["test"]
    kpi_row([("ROC-AUC", f"{m2['roc_auc']:.3f}", "ranking quality of the warning"),
             ("Recall", f"{m2['recall']:.1%}", f"of {HORIZON}-day failures flagged"),
             ("Precision", f"{m2['precision']:.1%}", "share of warnings that materialised"),
             ("F1-score", f"{m2['f1']:.3f}", "overall balance")])
    risk = engine.current_risk(FE, res2["model"], HORIZON)
    st.markdown("#### ⚠️ Current risk ranking (latest day of the active dataset)")
    top = risk.head(15)
    fig = px.bar(top, x="risk", y="machine_id", orientation="h",
                 labels={"risk": "Predicted failure risk (next 10 days)", "machine_id": ""},
                 color="risk", color_continuous_scale=[NAVY, ORANGE], range_color=[0, 1])
    fig.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(style_fig(fig, 460, legend_h=False), use_container_width=True)
    hi = risk[risk["risk"] >= 0.5]
    if len(hi):
        st.markdown(f"**{len(hi)} machine(s)** currently carry a >50% predicted risk of failing "
                    f"within {HORIZON} days: "
                    + ", ".join(f"**{r.machine_id}** ({r.risk:.0%})" for r in hi.head(8).itertuples()))
        st.download_button("⬇ Download full risk list (CSV)",
                           risk.to_csv(index=False).encode(), "machine_risk_list.csv", "text/csv")
    else:
        note("No machine is currently above the 50% alert threshold — the fleet looks stable.")
    st.caption("Probabilities are model estimates for prioritisation, not deterministic predictions: "
               "always combine the ranking with technician judgment.")

# ---------- Tab 5: data structure
with t5:
    st.subheader("Required data structure")
    note("Upload a file with <b>exactly these columns</b> (extra columns are ignored). "
         "One row = one machine on one day. The example dataset bundles this exact structure.")
    spec = pd.DataFrame({
        "Column": ["machine_id", "day", "failure"] + engine.SENSORS,
        "Type": ["text", "integer (1, 2, 3, …)", "0 or 1"] + ["number"] * 5,
        "Description": ["Unique identifier of the machine/tractor",
                        "Day of observation within the machine's monitoring window",
                        "1 = failure occurred on that day, 0 = no failure"] +
                       [f"Reading of sensor {i} (any consistent unit; currencies, "
                        "thousand separators and symbols are cleaned automatically)" for i in range(1, 6)],
        "Example": ["TR00001", "1", "0", "69.52", "423.12", "17.19", "48.30", "2.50"],
    })
    st.dataframe(spec, use_container_width=True, hide_index=True)
    st.download_button("⬇ Download CSV template", engine.template_csv(),
                       "predictive_maintenance_template.csv", "text/csv")
    st.markdown("**How the analysis works with your data:** "
                "① per-machine rolling sensor statistics (3-day and 7-day windows) and failure "
                "history are computed — ② a random forest is trained to predict *next-day* failures — "
                "③ a second model predicts failures *within the next 10 days* for the early-warning "
                "ranking. Models retrain from scratch every time you upload new data.")

footer()
