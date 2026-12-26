# ============================================================
# engine.py — data validation, feature engineering, models
# for the Predictive Maintenance use case (75 machines, daily
# sensor readings, binary failure flag).
# ============================================================
import io
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SENSORS = [f"sensor{i}" for i in range(1, 6)]
REQUIRED = ["machine_id", "day", "failure"] + SENSORS
EXAMPLE_SIZE = {"machines": 75, "rows": 13_767}


class DataError(ValueError):
    pass


# ---- loading & validation -----------------------------------
CANON = {"machineid": "machine_id", "day": "day", "failure": "failure",
         **{f"sensor{i}": f"sensor{i}" for i in range(1, 6)}}


def read_any(file_obj, name: str) -> pd.DataFrame:
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    return pd.read_csv(file_obj)


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map machine id / sensor_1 / Sensor1 / 'machine id' spellings to the canonical schema."""
    ren = {}
    for c in df.columns:
        cl = re.sub(r"[\s_]", "", str(c)).lower()
        if cl in CANON:
            ren[c] = CANON[cl]
    return df.rename(columns=ren)


def validate(df: pd.DataFrame):
    df = normalise_columns(df)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): <b>{', '.join(missing)}</b>. "
                        f"See the Data Structure tab for the exact layout, or download the template.")
    for c in ["day", "failure"] + SENSORS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[REQUIRED].isna().all().any():
        raise DataError(f"Column '{c}' could not be read as numbers." if False else
                        "One or more required columns contain no numeric values.")
    df = df.dropna(subset=["machine_id", "day", "failure"])
    if df.empty:
        raise DataError("No usable rows found (machine_id, day and failure must not be empty).")
    df["machine_id"] = df["machine_id"].astype(str)
    df["failure"] = (df["failure"] > 0).astype(int)
    df = df.dropna(subset=SENSORS, how="all")
    if len(df) < 50:
        raise DataError(f"At least ~50 rows are needed to train a model (found {len(df)}).")
    df = df.sort_values(["machine_id", "day"]).reset_index(drop=True)
    return df


# ---- feature engineering ------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-machine rolling sensor statistics + failure history (no future leakage)."""
    g = df.groupby("machine_id")
    out = df.copy()
    for s in SENSORS:
        out[f"{s}_mean3"] = g[s].transform(lambda x: x.rolling(3, min_periods=1).mean())
        out[f"{s}_std3"] = g[s].transform(lambda x: x.rolling(3, min_periods=2).std())
        out[f"{s}_mean7"] = g[s].transform(lambda x: x.rolling(7, min_periods=1).mean())
    out["failed_before"] = g["failure"].transform(lambda x: x.cumsum().shift(1, fill_value=0))
    out["days_since_failure"] = g.apply(
        lambda x: x["day"] - x.loc[x["failure"].eq(1), "day"].reindex(x.index).ffill().fillna(0)
    ).reset_index(level=0, drop=True) if False else out.groupby("machine_id").apply(
        lambda x: (x["day"] - x["day"].where(x["failure"].eq(1)).ffill().fillna(0))
    ).reset_index(level=0, drop=True)
    z = (df[SENSORS] - df[SENSORS].mean()) / (df[SENSORS].std() + 1e-9)
    out["sensor_stress"] = z.mean(axis=1)
    return out


FEATURES = SENSORS + [f"{s}_{sfx}" for s in SENSORS for sfx in ("mean3", "std3", "mean7")] + \
           ["failed_before", "days_since_failure", "sensor_stress"]


def targets(df: pd.DataFrame, horizon: int = 10) -> pd.DataFrame:
    """t+1 next-day failure target and 'failure within next `horizon` days' target."""
    g = df.groupby("machine_id")["failure"]
    out = df.copy()
    out["y_next_day"] = g.shift(-1, fill_value=0).astype(int)
    y_h = np.zeros(len(df))
    for k in range(1, horizon + 1):
        y_h = np.maximum(y_h, g.shift(-k, fill_value=0).to_numpy())
    out[f"y_next_{horizon}"] = y_h.astype(int)
    return out


# ---- modelling ----------------------------------------------
def time_split(df: pd.DataFrame, test_frac: float = 0.2):
    """Chronological split point so the test set is strictly in the future."""
    cutoff = df["day"].quantile(1 - test_frac)
    return df[df["day"] <= cutoff], df[df["day"] > cutoff]


def _metrics(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba) if y_true.nunique() > 1 else np.nan,
        "pr_auc": average_precision_score(y_true, proba) if y_true.nunique() > 1 else np.nan,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "confusion": confusion_matrix(y_true, pred, labels=[0, 1]),
        "rate": float(y_true.mean()),
    }


def train(df: pd.DataFrame, target: str):
    """Chronological train/test split, RF main model + logistic baseline."""
    tr, te = time_split(df)
    Xtr, ytr = tr[FEATURES], tr[target]
    Xte, yte = te[FEATURES], te[target]

    rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    res = {"model": rf, "test": _metrics(yte, rf.predict_proba(Xte)[:, 1]),
           "train": _metrics(ytr, rf.predict_proba(Xtr)[:, 1]), "n_train": len(tr), "n_test": len(te)}

    lr = Pipeline([("sc", StandardScaler()),
                   ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5))])
    lr.fit(Xtr, ytr)
    res["baseline"] = _metrics(yte, lr.predict_proba(Xte)[:, 1])
    res["importance"] = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    return res


def current_risk(df: pd.DataFrame, model, horizon: int = 10) -> pd.DataFrame:
    """Latest-day risk probability per machine, ranked (the early-warning list)."""
    latest = df.sort_values("day").groupby("machine_id").tail(1)
    proba = model.predict_proba(latest[FEATURES])[:, 1]
    out = latest[["machine_id", "day"] + SENSORS].copy()
    out["risk"] = np.round(proba, 3)
    return out.sort_values("risk", ascending=False).reset_index(drop=True)


def template_csv() -> bytes:
    buf = io.StringIO()
    n = 6
    tpl = pd.DataFrame({
        "machine_id": [f"TR{i:05d}" for i in range(1, n + 1)],
        "day": list(range(1, n + 1)),
        "failure": [0] * n,
        **{s: np.round(np.random.RandomState(i).uniform(10, 400, n), 3) for i, s in enumerate(SENSORS)},
    })
    tpl.to_csv(buf, index=False)
    return buf.getvalue().encode()
