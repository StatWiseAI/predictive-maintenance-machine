# Predictive Maintenance — Early Warning System (StatWise AI)

A production-grade Streamlit application that anticipates equipment failure from
daily multivariate sensor telemetry: **next-day failure prediction** plus a
**10-day early-warning system** that ranks machines by their predicted risk.

Part of the **StatWise AI** analytics portfolio — statwiseai.com.

---

## What it does

| Tab | Content |
|---|---|
| **Overview & quality** | Fleet KPIs, daily failure-rate trend, missing-value audit, data preview |
| **Sensor analytics** | Sensor distributions split by failure, correlation matrix, per-machine rolling profile with failure markers |
| **Next-day failure model** | Random forest predicting failure at t+1 from rolling sensor statistics and failure history — ROC-AUC, precision/recall/F1, confusion matrix, feature importance, logistic-regression baseline |
| **10-day early warning** | Second model targeting *failure within the next 10 days*; current per-machine risk ranking, alert list, downloadable risk CSV |
| **Data structure** | The exact required schema with a downloadable CSV template |

## Methodology notes (why this is honest analytics)

- **No future leakage:** all features (3-day/7-day rolling means & std, failure history, days since last failure, standardised sensor stress) use information up to day *t* only; targets are shifted forward.
- **Chronological train/test split:** the test window is strictly *after* the training window — the standard answer to autocorrelation in longitudinal equipment data (a random split would leak machine-level patterns and inflate scores).
- **Class imbalance** is handled with `class_weight="balanced"`; the confusion matrix and both AUCs are always shown so imbalance is visible, never hidden.
- **Probabilities are estimates for prioritisation** — the app states this on the risk tab.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Use your own data

Sidebar → *Upload my own data* → CSV or Excel with columns
`machine_id, day, failure, sensor1 … sensor5` (the tab *Data structure* documents
every variable; a template CSV is downloadable in-app). Column order is free;
`sensor_1`-style names are accepted; extra columns are ignored. Models retrain
from scratch on upload — nothing leaves the session.

## Deploy

- **Streamlit Community Cloud** (public demo): push this folder to GitHub →
  share.streamlit.io → main file `app.py`.
- **Connect Cloud / any container host:** use the included `Dockerfile`
  (`docker build -t pm-dashboard . && docker run -p 8501:8501 pm-dashboard`).

## Files

```
app.py               Streamlit application (UI + tabs)
statwise_theme.py    shared StatWise AI brand module (reused by all portfolio apps)
src/engine.py        validation, feature engineering, models, metrics
data/machinedata.csv bundled example dataset (75 machines, 13,767 rows)
requirements.txt     pinned dependencies
Dockerfile           container deployment
```

---
Demo application: predictions are analytical estimates for maintenance prioritisation,
not guarantees. Not certified for safety-critical decisions.
