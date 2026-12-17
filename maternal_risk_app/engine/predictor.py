"""Loads an EXISTING trained model and exposes one uniform interface.

Supported files
  * .joblib / .pkl  - a dict bundle {"model", "raw_features", "features", "labels"}
                      (as saved by the training notebook) or a plain scikit-learn
                      estimator / pipeline.
  * .onnx           - e.g. an XGBoost model exported with onnxmltools.

The model is never retrained, modified or saved back by this module.

SECURITY: .joblib/.pkl files are Python pickles and can run code when loaded.
Only load model files that you created yourself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .features import RAW_FEATURES, ENGINEERED_FEATURES, CLASS_ORDER, add_features


class ModelLoadError(Exception):
    pass


@dataclass
class RiskPredictor:
    estimator: object
    kind: str                       # "sklearn" | "onnx"
    input_columns: list             # exact columns / order sent to the model
    engineer: bool                  # apply add_features() before selecting columns
    source: str = ""
    supports_proba: bool = True
    class_columns: list = field(default_factory=lambda: [0, 1, 2])  # proba column index per class 0,1,2
    notes: list = field(default_factory=list)
    _onnx_input: Optional[str] = None
    _use_frame: bool = True

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_file(cls, path, raw_order: Optional[list] = None) -> "RiskPredictor":
        path = Path(path)
        if not path.exists():
            raise ModelLoadError(f"Model file not found: {path}")
        raw_order = list(raw_order or RAW_FEATURES)
        if sorted(raw_order) != sorted(RAW_FEATURES):
            raise ModelLoadError(f"Input order must contain exactly these six features: {RAW_FEATURES}")
        suffix = path.suffix.lower()
        if suffix == ".onnx":
            return cls._from_onnx(path, raw_order)
        if suffix in (".joblib", ".pkl", ".pickle", ".sav"):
            return cls._from_pickle(path, raw_order)
        raise ModelLoadError(f"Unsupported model file type: {suffix}")

    @classmethod
    def _from_pickle(cls, path, raw_order):
        import joblib
        try:
            obj = joblib.load(path)
        except Exception as e:  # version mismatch, missing module, corrupt file ...
            raise ModelLoadError(
                f"Could not load the model ({type(e).__name__}: {e}). "
                "If this mentions a version or a missing module, install the same scikit-learn / "
                "xgboost / lightgbm versions that were used for training."
            ) from e
        notes = []
        if isinstance(obj, dict) and "model" in obj:
            est = obj["model"]
            raw = obj.get("raw_features") or raw_order
            feats = obj.get("features") or raw
            engineer = list(feats) != list(raw)
            cols = list(feats)
            notes.append("Loaded training bundle (model + feature list).")
        else:
            est = obj
            names = getattr(est, "feature_names_in_", None)
            if names is not None:
                cols = list(names)
                engineer = any(c not in RAW_FEATURES for c in cols)
                if engineer and not set(cols) <= set(ENGINEERED_FEATURES):
                    raise ModelLoadError(f"Model expects unknown columns: {sorted(set(cols) - set(ENGINEERED_FEATURES))}")
                notes.append("Feature names/order read from the model itself.")
            else:
                n = getattr(est, "n_features_in_", None)
                if n == len(RAW_FEATURES) or n is None:
                    cols, engineer = raw_order, False
                    notes.append("Model has no stored feature names: using the input order set in the sidebar.")
                elif n == len(ENGINEERED_FEATURES):
                    cols, engineer = list(ENGINEERED_FEATURES), True
                    notes.append("Model expects 19 inputs: assuming the standard engineered feature order.")
                else:
                    raise ModelLoadError(f"Model expects {n} input features; this app supports 6 raw or 19 engineered.")
        if not hasattr(est, "predict"):
            raise ModelLoadError("The loaded object is not a model (no predict method).")
        supports = hasattr(est, "predict_proba")
        if not supports:
            notes.append("Model has no predict_proba: probabilities are shown as 0/1 (one-hot).")
        obj_ = cls(estimator=est, kind="sklearn", input_columns=cols, engineer=engineer,
                   source=str(path), supports_proba=supports, notes=notes,
                   _use_frame=hasattr(est, "feature_names_in_") or isinstance(obj, dict))
        obj_.class_columns = obj_._map_classes(getattr(est, "classes_", None))
        return obj_

    @classmethod
    def _from_onnx(cls, path, raw_order):
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as e:
            raise ModelLoadError(f"Could not load the ONNX model ({type(e).__name__}: {e})") from e
        inp = sess.get_inputs()[0]
        n = inp.shape[1] if len(inp.shape) > 1 else None
        if n == len(RAW_FEATURES):
            cols, engineer = raw_order, False
            notes = ["ONNX files do not store feature names: using the input order set in the sidebar."]
        elif n == len(ENGINEERED_FEATURES):
            cols, engineer = list(ENGINEERED_FEATURES), True
            notes = ["ONNX model expects 19 inputs: assuming the standard engineered feature order."]
        else:
            raise ModelLoadError(f"ONNX model expects {n} inputs; this app supports 6 raw or 19 engineered.")
        return cls(estimator=sess, kind="onnx", input_columns=cols, engineer=engineer, source=str(path),
                   supports_proba=len(sess.get_outputs()) > 1, notes=notes, _onnx_input=inp.name, _use_frame=False)

    def _map_classes(self, classes):
        if classes is None:
            return [0, 1, 2]
        classes = list(classes)
        try:
            if all(isinstance(c, (int, np.integer)) for c in classes):
                return [classes.index(c) for c in CLASS_ORDER]
            low = [str(c).lower() for c in classes]
            find = lambda w: next(i for i, c in enumerate(low) if w in c)
            return [find("low"), find("mid"), find("high")]
        except (ValueError, StopIteration):
            raise ModelLoadError(f"Cannot map model classes {classes} to Low/Mid/High risk (0/1/2).")

    # --------------------------------------------------------------- prediction
    def _prepare(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in RAW_FEATURES if c not in df_raw.columns]
        if missing:
            raise ValueError(f"Missing input column(s): {missing}")
        d = df_raw[RAW_FEATURES].astype(float)
        if self.engineer:
            d = add_features(d)
        return d[self.input_columns]

    def predict_proba(self, df_raw: pd.DataFrame) -> np.ndarray:
        """Probabilities, shape (n, 3), columns = Low, Mid, High."""
        X = self._prepare(df_raw)
        if self.kind == "onnx":
            outs = self.estimator.run(None, {self._onnx_input: X.values.astype(np.float32)})
            p = outs[1]
            if isinstance(p, list) and p and isinstance(p[0], dict):
                keys = sorted(p[0])
                p = np.array([[row[k] for k in keys] for row in p])
            p = np.asarray(p, dtype=float)
            return p[:, self.class_columns]
        arg = X if self._use_frame else X.values
        if self.supports_proba:
            p = np.asarray(self.estimator.predict_proba(arg), dtype=float)
            return p[:, self.class_columns]
        pred = np.asarray(self.estimator.predict(arg))
        return np.eye(3)[pred.astype(int)]

    def predict(self, df_raw: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(df_raw).argmax(axis=1)

    # ------------------------------------------------------------------- info
    def describe(self) -> dict:
        est = self.estimator
        info = {
            "Model type": "ONNX Runtime session" if self.kind == "onnx" else type(est).__name__,
            "File": Path(self.source).name,
            "Format": self.kind,
            "Raw inputs (order)": ", ".join(c for c in self.input_columns if c in RAW_FEATURES),
            "Model input columns": len(self.input_columns),
            "Feature engineering applied": "Yes (add_features)" if self.engineer else "No",
            "Probability output": "Yes" if self.supports_proba else "No",
            "Class mapping": "0 = Low Risk, 1 = Mid Risk, 2 = High Risk",
        }
        steps = getattr(est, "steps", None)
        if steps:
            info["Pipeline steps"] = " → ".join(f"{n} ({type(s).__name__})" for n, s in steps)
            last = steps[-1][1]
            if hasattr(last, "estimators"):
                info["Ensemble members"] = ", ".join(n for n, _ in last.estimators)
        elif hasattr(est, "estimators"):
            info["Ensemble members"] = ", ".join(n for n, _ in est.estimators)
        return info

    def verify(self, df_labeled: Optional[pd.DataFrame] = None, n_sample: int = 500) -> list:
        """Sanity checks. Returns a list of (check, status, detail); status in ok/warn/fail."""
        checks = []
        names = getattr(self.estimator, "feature_names_in_", None)
        if names is not None:
            same = list(names) == list(self.input_columns)
            checks.append(("Feature order matches the model's stored names", "ok" if same else "fail",
                           f"{list(names)[:8]}{'...' if len(names) > 8 else ''}"))
        else:
            checks.append(("Feature order", "warn",
                           "This model file does not store feature names, so the order cannot be verified "
                           "from the file. Confirm it matches your training order: " + ", ".join(self.input_columns[:6])))
        checks.append(("Six clinical inputs used", "ok", ", ".join(RAW_FEATURES)))
        probe = pd.DataFrame([[25, 98.6, 120, 80, 5.5, 80]], columns=RAW_FEATURES)
        try:
            p = self.predict_proba(probe)
            ok_sum = np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-3)
            checks.append(("Probabilities are valid (finite, sum to 1)", "ok" if ok_sum else "fail",
                           f"sample output: {np.round(p[0], 3).tolist()}"))
        except Exception as e:
            checks.append(("Model can predict", "fail", f"{type(e).__name__}: {e}"))
            return checks
        if df_labeled is not None and "Risk" in df_labeled.columns and len(df_labeled):
            s = df_labeled.sample(min(n_sample, len(df_labeled)), random_state=0)
            acc = float((self.predict(s) == s["Risk"].values).mean())
            status = "ok" if acc >= 0.6 else "warn"
            detail = f"{acc:.1%} accuracy on {len(s)} dataset rows"
            if status == "warn":
                detail += " - unusually low; the input order, units, or label encoding may not match training."
            checks.append(("Reference check on the loaded dataset", status, detail))
        return checks
