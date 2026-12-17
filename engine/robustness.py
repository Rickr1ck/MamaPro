"""Controlled perturbation tests. Everything produced here is SIMULATED, not a clinical observation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import RAW_FEATURES, CLASS_NAMES
from .predictor import RiskPredictor


def sweep_feature(predictor: RiskPredictor, base: dict, feature: str, deltas) -> pd.DataFrame:
    """Vary one feature by fixed deltas around `base`, everything else unchanged."""
    rows = []
    for d in deltas:
        r = dict(base)
        r[feature] = base[feature] + d
        rows.append(r)
    X = pd.DataFrame(rows)[RAW_FEATURES]
    P = predictor.predict_proba(X)
    out = X.copy()
    out.insert(0, "Change", list(deltas))
    out["Predicted"] = [CLASS_NAMES[i] for i in P.argmax(1)]
    for c, n in CLASS_NAMES.items():
        out[f"P({n})"] = P[:, c]
    base_pred = predictor.predict(pd.DataFrame([base])[RAW_FEATURES])[0]
    out["Changed vs baseline"] = P.argmax(1) != base_pred
    return out


def one_at_a_time(predictor: RiskPredictor, base: dict, steps: dict) -> pd.DataFrame:
    """Apply a single +/- step to each feature separately and report the effect."""
    b = pd.DataFrame([base])[RAW_FEATURES]
    p0 = predictor.predict_proba(b)[0]
    rows = []
    for f, step in steps.items():
        for sign in (-1, 1):
            r = dict(base); r[f] = base[f] + sign * step
            p = predictor.predict_proba(pd.DataFrame([r])[RAW_FEATURES])[0]
            rows.append({"Feature": f, "Change": sign * step, "New value": r[f],
                         "Predicted": CLASS_NAMES[int(p.argmax())],
                         "Max probability shift": float(np.abs(p - p0).max()),
                         "Class changed": int(p.argmax()) != int(p0.argmax())})
    return pd.DataFrame(rows)


def noise_stability(predictor: RiskPredictor, base: dict, sd: dict, n: int = 300, scale: float = 0.1,
                    seed: int = 0) -> dict:
    """Add seeded Gaussian noise (scale x feature SD) and measure how stable the prediction is."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame([base] * n)[RAW_FEATURES].astype(float)
    for f in RAW_FEATURES:
        X[f] = X[f] + rng.normal(0, scale * sd[f], n)
    P = predictor.predict_proba(X)
    base_p = predictor.predict_proba(pd.DataFrame([base])[RAW_FEATURES])[0]
    base_c = int(base_p.argmax())
    pred = P.argmax(1)
    return {
        "baseline_class": base_c, "baseline_proba": base_p,
        "same_class_rate": float((pred == base_c).mean()),
        "class_counts": {CLASS_NAMES[c]: int((pred == c).sum()) for c in CLASS_NAMES},
        "proba_mean": P.mean(0), "proba_std": P.std(0), "samples": X.assign(Predicted=[CLASS_NAMES[i] for i in pred]),
    }
