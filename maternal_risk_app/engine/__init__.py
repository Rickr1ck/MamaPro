"""Prediction engine for the Maternal Health Risk model.

Nothing in this package imports Streamlit, so it can be reused as-is behind an API
(FastAPI / Flask) for the Flutter app.
"""
from .features import (RAW_FEATURES, ENGINEERED_FEATURES, CLASS_NAMES, CLASS_ORDER,
                       add_features, normalize_dataset, encode_risk)
from .predictor import RiskPredictor, ModelLoadError

__all__ = ["RAW_FEATURES", "ENGINEERED_FEATURES", "CLASS_NAMES", "CLASS_ORDER", "add_features",
           "normalize_dataset", "encode_risk", "RiskPredictor", "ModelLoadError"]
