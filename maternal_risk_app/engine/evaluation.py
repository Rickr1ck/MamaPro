"""Metrics for the 3-class risk model, with extra focus on missed high-risk cases."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from .features import CLASS_NAMES, CLASS_ORDER, RAW_FEATURES

NAMES = [CLASS_NAMES[c] for c in CLASS_ORDER]


def evaluate(y_true, proba) -> dict:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    y_pred = proba.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_ORDER, zero_division=0)
    per_class = pd.DataFrame({"Class": NAMES, "Precision": p, "Recall": r, "F1": f, "Support": s})
    avg = {}
    for kind in ("macro", "weighted"):
        pp, rr, ff, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_ORDER, average=kind, zero_division=0)
        avg[kind] = {"Precision": pp, "Recall": rr, "F1": ff}
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    res = {
        "n": len(y_true), "accuracy": accuracy_score(y_true, y_pred), "per_class": per_class, "avg": avg,
        "confusion": cm, "report": classification_report(y_true, y_pred, labels=CLASS_ORDER, target_names=NAMES, zero_division=0),
        "y_pred": y_pred, "roc_auc_macro": None, "roc_auc_weighted": None, "roc": {}, "pr": {}, "ap": {},
        "curve_note": None,
    }
    onehot = np.eye(3)[y_true]
    present = [c for c in CLASS_ORDER if onehot[:, c].sum() > 0 and onehot[:, c].sum() < len(y_true)]
    if len(present) == 3:
        try:
            res["roc_auc_macro"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=CLASS_ORDER)
            res["roc_auc_weighted"] = roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=CLASS_ORDER)
        except ValueError as e:
            res["curve_note"] = str(e)
    else:
        res["curve_note"] = "ROC-AUC and precision-recall need all three classes present in the evaluation data."
    for c in present:
        fpr, tpr, _ = roc_curve(onehot[:, c], proba[:, c])
        pr, rc, _ = precision_recall_curve(onehot[:, c], proba[:, c])
        res["roc"][c] = (fpr, tpr, roc_auc_score(onehot[:, c], proba[:, c]))
        res["pr"][c] = (rc, pr)
        res["ap"][c] = average_precision_score(onehot[:, c], proba[:, c])
    # when probabilities are one-hot (no predict_proba) curves are meaningless
    if np.all(np.isin(proba, [0.0, 1.0])):
        res["roc"], res["pr"], res["ap"] = {}, {}, {}
        res["roc_auc_macro"] = res["roc_auc_weighted"] = None
        res["curve_note"] = "The model has no probability output, so ROC / precision-recall curves are not available."
    return res


def high_risk_analysis(df: pd.DataFrame, y_true, proba) -> dict:
    """Focus on high-risk cases that the model failed to flag."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(proba).argmax(1)
    high = y_true == 2
    fn = high & (y_pred != 2)
    out = {
        "n_high": int(high.sum()), "false_negatives": int(fn.sum()),
        "missed_as_low": int((high & (y_pred == 0)).sum()), "missed_as_mid": int((high & (y_pred == 1)).sum()),
        "fn_rate": float(fn.sum() / high.sum()) if high.sum() else float("nan"),
        "high_recall": float((high & (y_pred == 2)).sum() / high.sum()) if high.sum() else float("nan"),
        "false_alarms": int(((y_true != 2) & (y_pred == 2)).sum()),
    }
    rows = df.loc[fn, RAW_FEATURES].copy()
    rows["Actual"] = [CLASS_NAMES[i] for i in y_true[fn]]
    rows["Predicted"] = [CLASS_NAMES[i] for i in y_pred[fn]]
    for c in CLASS_ORDER:
        rows[f"P({CLASS_NAMES[c]})"] = np.asarray(proba)[fn, c].round(3)
    out["fn_table"] = rows.reset_index().rename(columns={"index": "Row"})
    return out
