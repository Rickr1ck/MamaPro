"""Feature definitions, dataset normalisation and the (optional) feature engineering step.

`add_features` must stay IDENTICAL to the function used when the model was trained.
It is only applied when the loaded model expects the engineered columns.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

RAW_FEATURES = ["Age", "BodyTemp", "SystolicBP", "DiastolicBP", "BS", "HeartRate"]
CLASS_NAMES = {0: "Low Risk", 1: "Mid Risk", 2: "High Risk"}
CLASS_ORDER = [0, 1, 2]

ENGINEERED_FEATURES = RAW_FEATURES + [
    "PulsePressure", "MAP", "ShockIndex", "TempDev", "HRDev", "SBPDev", "DBPDev",
    "Hypertension", "Fever", "LowTemp", "HighHR", "LowHR", "HighBS",
]

# Plausibility limits used for input validation (not for the model).
INPUT_LIMITS = {
    "Age": (10, 70, "years"),
    "BodyTemp": (90.0, 108.0, "°F"),
    "SystolicBP": (60, 230, "mmHg"),
    "DiastolicBP": (30, 150, "mmHg"),
    "BS": (1.0, 25.0, "dataset-defined unit"),
    "HeartRate": (30, 220, "bpm"),
}

_ALIASES = {
    "age": "Age",
    "bodytemp": "BodyTemp", "bodytemperaturef": "BodyTemp", "bodytemperature": "BodyTemp",
    "systolicbp": "SystolicBP", "systolicbloodpressuremmhg": "SystolicBP",
    "diastolicbp": "DiastolicBP", "diastolicbloodpressuremmhg": "DiastolicBP",
    "bs": "BS", "bloodsugar": "BS", "bloodglucosefastinghourmgdl": "BS",
    "heartrate": "HeartRate", "heartratebpm": "HeartRate",
    "risk": "Risk", "status": "Risk", "risklevel": "Risk",
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["PulsePressure"] = d["SystolicBP"] - d["DiastolicBP"]
    d["MAP"] = (d["SystolicBP"] + 2 * d["DiastolicBP"]) / 3
    d["ShockIndex"] = d["HeartRate"] / d["SystolicBP"]
    d["TempDev"] = (d["BodyTemp"] - 98.6).abs()
    d["HRDev"] = (d["HeartRate"] - 78).abs()
    d["SBPDev"] = (d["SystolicBP"] - 125).abs()
    d["DBPDev"] = (d["DiastolicBP"] - 83).abs()
    d["Hypertension"] = ((d["SystolicBP"] >= 140) | (d["DiastolicBP"] >= 90)).astype(int)
    d["Fever"] = (d["BodyTemp"] >= 100.4).astype(int)
    d["LowTemp"] = (d["BodyTemp"] < 97.5).astype(int)
    d["HighHR"] = (d["HeartRate"] > 100).astype(int)
    d["LowHR"] = (d["HeartRate"] < 60).astype(int)
    d["HighBS"] = (d["BS"] >= 6.9).astype(int)
    return d


def encode_risk(s: pd.Series) -> pd.Series:
    """Return the risk label as integers 0/1/2 (low/mid/high). Accepts ints or text."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(int)

    def one(v):
        t = str(v).strip().lower()
        if "low" in t:
            return 0
        if "mid" in t or "medium" in t:
            return 1
        if "high" in t:
            return 2
        return np.nan

    out = s.map(one)
    if out.isna().any():
        bad = sorted(set(s[out.isna()].astype(str)))[:5]
        raise ValueError(f"Unrecognised risk labels: {bad}")
    return out.astype(int)


def normalize_dataset(df: pd.DataFrame):
    """Rename known columns to the six model inputs (+ Risk) and report what happened.

    Returns (frame, messages). The frame keeps only the six features and Risk (if present).
    """
    msgs = []
    rename = {}
    for c in df.columns:
        k = _key(c)
        if k in _ALIASES and _ALIASES[k] not in rename.values():
            rename[c] = _ALIASES[k]
    out = df.rename(columns=rename)
    missing = [c for c in RAW_FEATURES if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Found: {list(df.columns)}")
    keep = RAW_FEATURES + (["Risk"] if "Risk" in out.columns else [])
    dropped = [c for c in out.columns if c not in keep]
    if dropped:
        msgs.append(f"Ignored columns: {dropped}")
    if any(k != v for k, v in rename.items()):
        msgs.append("Renamed: " + ", ".join(f"{k} → {v}" for k, v in rename.items() if k != v))
    out = out[keep].copy()
    for c in RAW_FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    n_before = len(out)
    out = out.dropna(subset=RAW_FEATURES)
    if len(out) < n_before:
        msgs.append(f"Removed {n_before - len(out)} rows with missing/non-numeric feature values.")
    if "Risk" in out.columns:
        out["Risk"] = encode_risk(out["Risk"])
    return out.reset_index(drop=True), msgs
