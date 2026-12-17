# Maternal Health Risk - Model Testing Dashboard

Streamlit app for testing and validating your **existing** trained model. It never retrains, edits or
overwrites the model. All prediction logic is in `engine/` (no Streamlit imports), so the same code can
sit behind an API for the Flutter app.

> Predictions are experimental model outputs, not medical diagnoses.

## Folder structure
```
maternal_risk_app/
├── app.py                  # Streamlit interface (6 pages)
├── engine/
│   ├── features.py         # six inputs, add_features(), dataset column normalisation, label encoding
│   ├── predictor.py        # loads .joblib / .pkl / .onnx models, uniform predict_proba()
│   ├── evaluation.py       # metrics, ROC-AUC, precision-recall, high-risk false negatives
│   ├── scenarios.py        # scenario input presets (no expected labels)
│   ├── robustness.py       # controlled perturbations + noise stability
│   └── explain.py          # SHAP on the six clinical inputs
├── models/                 # put your trained model here (optional)
├── data/                   # put your original dataset here (optional)
├── tests/test_engine.py
├── requirements.txt
└── .streamlit/config.toml
```

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501.

**Use the same scikit-learn version you trained with.** In your Colab notebook run
`import sklearn; print(sklearn.__version__)` and install exactly that (`pip install scikit-learn==X.Y.Z`),
otherwise loading a `.joblib` can fail or behave differently. If the model contains XGBoost or LightGBM,
install those too.

## Loading your model and data
Either copy files into `models/` and `data/` before starting, or use **Model & datasets** in the sidebar:

| What | Accepted |
|---|---|
| Trained model | `.joblib` bundle from the training notebook (`maternal_risk_logreg.joblib`), a plain scikit-learn model, or `.onnx` |
| Original dataset | `.csv` (original headers are recognised) or `.pkl` DataFrame |
| Test dataset | `.csv` / `.pkl` with the six features and a `Risk` (0/1/2) or `Status` ("low risk", ...) column |

Optional environment variables: `MRA_MODEL_PATH`, `MRA_DATA_PATH`, `MRA_TEST_PATH`.

**Security:** `.joblib` / `.pkl` files can run code when opened. Only load files you created.

### How the app identifies your model's inputs
- Training bundle: the exact feature list is stored in it, and feature engineering is applied automatically
  when the model needs the 19 engineered columns (`engine/features.py::add_features` must match training).
- Plain scikit-learn model with stored feature names: names and order are read from the model.
- Models without feature names (some sklearn models, **all ONNX files**): the order cannot be read from the file.
  Set it in the sidebar (default `Age, BodyTemp, SystolicBP, DiastolicBP, BS, HeartRate`). The Overview page runs
  a reference check on your labelled data and warns if accuracy looks like chance, a sign of wrong order or units.
- Class mapping is fixed to 0 = Low, 1 = Mid, 2 = High (`predict_proba` columns are re-ordered using the model's `classes_`).

## Pages
1. **Overview** - model details, integrity checks, headline performance.
2. **Risk Prediction** - validated manual input, predicted class, three probabilities, chart, optional SHAP explanation.
3. **Scenario Testing** - editable scenario table (normal, high BP, high blood sugar, abnormal temperature, unusual heart rate, multiple abnormal), predictions, comparison.
4. **Model Evaluation** - accuracy, precision, recall, F1 (macro/weighted), confusion matrix, classification report, ROC-AUC, precision-recall, plus a high-risk false-negative analysis.
5. **Robustness Testing** - one-feature sweeps, small steps, seeded noise test. Clearly marked as simulated.
6. **Dataset Analysis** - columns, class distribution, distributions, correlations.

## Things to keep in mind
- Evaluate on a **separate test file** that was not used for training. The app warns when you evaluate on the original dataset.
- Blood sugar (`BS`) is "dataset-defined": your data's fasting-glucose values range about 3.5-8.9 (looks like mmol/L, although the column header says mg/dl). Keep the same unit and column you trained on.
- SHAP uses a model-agnostic approximation (KernelExplainer, 30 background rows); it takes about 10-30 s and values are estimates.
- Inputs outside the training range trigger a warning: predictions there are extrapolation.

## Reusing the engine behind an API (for Flutter)
```python
from engine import RiskPredictor
import pandas as pd
predictor = RiskPredictor.from_file("models/maternal_risk_logreg.joblib")
proba = predictor.predict_proba(pd.DataFrame([{"Age": 25, "BodyTemp": 98.6, "SystolicBP": 120,
                                               "DiastolicBP": 80, "BS": 5.5, "HeartRate": 80}]))[0]
```
Wrap those lines in a FastAPI route (see the Render example from earlier) and the Flutter app only needs HTTP calls.

## Tests
`python -m pytest tests -q` (uses a tiny throw-away model; it does not touch yours).
