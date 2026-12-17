"""SHAP explanations on the six clinical inputs (model-agnostic KernelExplainer).

Works for any model the predictor can load (scikit-learn, ONNX, ensembles) because it only calls
predict_proba. Returns None if the `shap` package is not installed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import RAW_FEATURES, CLASS_NAMES
from .predictor import RiskPredictor


def shap_available() -> bool:
    try:
        import shap  # noqa: F401
        return True
    except Exception:
        return False


def explain_row(predictor: RiskPredictor, background: pd.DataFrame, row: pd.DataFrame,
                n_background: int = 30, nsamples: int = 300, seed: int = 0):
    """Returns (shap_values DataFrame [feature x class], base_values array[3])."""
    import shap
    bg = background[RAW_FEATURES].sample(min(n_background, len(background)), random_state=seed)
    f = lambda a: predictor.predict_proba(pd.DataFrame(a, columns=RAW_FEATURES))
    ex = shap.KernelExplainer(f, bg.values.astype(float))
    sv = ex.shap_values(row[RAW_FEATURES].values.astype(float), nsamples=nsamples, silent=True)
    sv = np.asarray(sv)
    if sv.ndim == 3:                       # (1, features, classes)
        sv = sv[0]
    elif sv.ndim == 2 and sv.shape[0] == 3:  # (classes, features)
        sv = sv.T
    df = pd.DataFrame(sv, index=RAW_FEATURES, columns=[CLASS_NAMES[c] for c in range(3)])
    base = np.asarray(ex.expected_value, dtype=float).reshape(-1)
    return df, base
