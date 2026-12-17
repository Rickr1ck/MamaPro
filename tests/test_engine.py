"""Run with:  python -m pytest tests -q     (uses a tiny throw-away model, not your real one)"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from engine import RAW_FEATURES, RiskPredictor, ModelLoadError, add_features, normalize_dataset
from engine.evaluation import evaluate, high_risk_analysis
from engine.robustness import sweep_feature, noise_stability


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"Age": rng.integers(18, 40, n), "BodyTemp": rng.normal(98.6, 1, n),
                       "SystolicBP": rng.integers(95, 165, n), "DiastolicBP": rng.integers(60, 100, n),
                       "BS": rng.normal(5.5, 1, n), "HeartRate": rng.integers(60, 110, n)})
    score = (df.SystolicBP - 120) / 20 + (df.BS - 5.5) + rng.normal(0, .5, n)
    df["Risk"] = pd.cut(score, [-99, -.3, .6, 99], labels=[0, 1, 2]).astype(int)
    return df


@pytest.fixture(scope="module")
def model_path(data):
    m = LogisticRegression(max_iter=2000).fit(data[RAW_FEATURES].values, data.Risk)
    p = Path(tempfile.mkdtemp()) / "m.joblib"
    joblib.dump(m, p)
    return p


def test_probabilities_valid(model_path, data):
    p = RiskPredictor.from_file(model_path)
    P = p.predict_proba(data)
    assert P.shape == (len(data), 3) and np.allclose(P.sum(1), 1)


def test_wrong_order_is_rejected(model_path):
    with pytest.raises(ModelLoadError):
        RiskPredictor.from_file(model_path, ["Age", "BS"])


def test_missing_file():
    with pytest.raises(ModelLoadError):
        RiskPredictor.from_file("nope.joblib")


def test_feature_engineering_has_19_columns(data):
    assert add_features(data[RAW_FEATURES]).shape[1] == 19


def test_normalize_original_headers():
    raw = pd.DataFrame({"Age": [25], "Body Temperature(F) ": [98.6], "Heart rate(bpm)": [80],
                        "Systolic Blood Pressure(mm Hg)": [120], "Diastolic Blood Pressure(mm Hg)": [80],
                        "Blood Glucose(Fasting hour-mg/dl)": [5.5], "Status": ["mid risk"], "Name": ["x"]})
    df, msgs = normalize_dataset(raw)
    assert list(df.columns) == RAW_FEATURES + ["Risk"] and df.Risk.iloc[0] == 1


def test_evaluation_and_high_risk(model_path, data):
    p = RiskPredictor.from_file(model_path)
    P = p.predict_proba(data)
    r = evaluate(data.Risk, P)
    assert 0 <= r["accuracy"] <= 1 and r["roc_auc_macro"] > .5
    h = high_risk_analysis(data, data.Risk, P)
    assert h["false_negatives"] + int(round(h["high_recall"] * h["n_high"])) == h["n_high"]


def test_robustness_is_deterministic(model_path, data):
    p = RiskPredictor.from_file(model_path)
    base = data[RAW_FEATURES].median().to_dict()
    s1 = sweep_feature(p, base, "SystolicBP", [-10, 0, 10])
    assert not s1.loc[s1.Change == 0, "Changed vs baseline"].iloc[0]
    sd = data[RAW_FEATURES].std().to_dict()
    a = noise_stability(p, base, sd, n=50, seed=1)["same_class_rate"]
    b = noise_stability(p, base, sd, n=50, seed=1)["same_class_rate"]
    assert a == b
