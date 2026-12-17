"""Maternal Health Risk - model testing dashboard (Streamlit).

Run:  streamlit run app.py
All model logic lives in the `engine` package (no Streamlit imports there)."""
from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import (CLASS_NAMES, RAW_FEATURES, RiskPredictor, ModelLoadError, normalize_dataset)
from engine.evaluation import evaluate, high_risk_analysis
from engine.explain import explain_row, shap_available
from engine.features import INPUT_LIMITS
from engine.robustness import noise_stability, one_at_a_time, sweep_feature
from engine.scenarios import default_scenarios

APP_DIR = Path(__file__).parent
COLORS = {"Low Risk": "#2E9E6B", "Mid Risk": "#E0A21B", "High Risk": "#D64545"}
CLASS_LIST = [CLASS_NAMES[i] for i in range(3)]
PAGES = ["Overview", "Risk Prediction", "Scenario Testing", "Model Evaluation",
         "Robustness Testing", "Dataset Analysis"]
DISCLAIMER = ("**Experimental model output - not a medical diagnosis.** This tool is part of a capstone "
              "validation project and must not be used to make clinical decisions.")

st.set_page_config(page_title="Maternal Risk Model Tester", page_icon="🩺", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.risk-card {border-radius: 14px; padding: 18px 22px; color: white; margin-bottom: 8px;}
.risk-card h2 {margin: 0; color: white;} .risk-card p {margin: 2px 0 0 0; opacity: .9;}
.sim-banner {background:#FFF4D6; border-left:5px solid #E0A21B; padding:10px 14px; border-radius:6px; margin-bottom:12px; color:#5b4300;}
.disclaimer {background:#EAF2FB; border-left:5px solid #2F6FB3; padding:8px 14px; border-radius:6px; margin-bottom:14px; color:#17375e; font-size:0.92rem;}
@media (max-width: 760px) {.block-container {padding: 1rem .6rem;}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ state / loading
def _ss(key, default=None):
    return st.session_state.get(key, default)


def read_table(file_or_path, name: str) -> pd.DataFrame:
    n = name.lower()
    if n.endswith(".csv"):
        return pd.read_csv(file_or_path)
    if n.endswith((".pkl", ".pickle")):  # pandas pickle: only load files you created
        return pd.read_pickle(file_or_path)
    raise ValueError("Use a .csv or .pkl (pandas DataFrame) file.")


def load_dataset(slot: str, source, name: str):
    try:
        raw = read_table(source, name)
        df, msgs = normalize_dataset(raw)
        st.session_state[slot] = df
        st.session_state[slot + "_name"] = name
        st.session_state[slot + "_msgs"] = msgs
        st.session_state[slot + "_cols"] = list(raw.columns)
        return True
    except Exception as e:
        st.sidebar.error(f"{name}: {e}")
        return False


def parse_order(text: str):
    order = [t.strip() for t in text.split(",") if t.strip()]
    if sorted(order) != sorted(RAW_FEATURES):
        return None
    return order


def first_file(folder: Path, exts):
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in exts)
    return files[0] if files else None


def autoload():
    """Load defaults once per session: env vars, else the first file in models/ and data/."""
    if _ss("autoloaded"):
        return
    st.session_state["autoloaded"] = True
    mp = os.environ.get("MRA_MODEL_PATH") or first_file(APP_DIR / "models", {".joblib", ".pkl", ".onnx"})
    if mp:
        try:
            st.session_state["predictor"] = RiskPredictor.from_file(mp)
        except ModelLoadError as e:
            st.session_state["model_error"] = str(e)
    dp = os.environ.get("MRA_DATA_PATH") or first_file(APP_DIR / "data", {".csv", ".pkl"})
    if dp:
        load_dataset("data", str(dp), Path(dp).name)
    tp = os.environ.get("MRA_TEST_PATH")
    if tp:
        load_dataset("test", str(tp), Path(tp).name)


def sidebar():
    st.sidebar.title("🩺 Maternal Risk Tester")
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
    st.sidebar.divider()
    with st.sidebar.expander("Model & datasets", expanded=not _ss("predictor")):
        st.caption("Your trained model is loaded as-is. It is never retrained, modified or overwritten.")
        order_txt = st.text_input("Input order (only used if the model file has no feature names)",
                                  ", ".join(RAW_FEATURES))
        up = st.file_uploader("Trained model (.joblib, .pkl, .onnx)", type=["joblib", "pkl", "onnx"], key="up_model")
        st.caption("⚠️ .joblib/.pkl files can run code when loaded. Only open your own files.")
        if up is not None and _ss("loaded_model_sig") != (up.name, up.size, order_txt):
            order = parse_order(order_txt)
            if order is None:
                st.error("Input order must list each of the six features exactly once.")
            else:
                tmp = Path(tempfile.mkdtemp()) / up.name
                tmp.write_bytes(up.getvalue())
                try:
                    st.session_state["predictor"] = RiskPredictor.from_file(tmp, order)
                    st.session_state["loaded_model_sig"] = (up.name, up.size, order_txt)
                    st.session_state.pop("model_error", None)
                    st.session_state.pop("shap", None)
                except ModelLoadError as e:
                    st.session_state["model_error"] = str(e)
        up_d = st.file_uploader("Original dataset (.csv / .pkl)", type=["csv", "pkl"], key="up_data")
        if up_d is not None and _ss("data_sig") != (up_d.name, up_d.size):
            if load_dataset("data", io.BytesIO(up_d.getvalue()), up_d.name):
                st.session_state["data_sig"] = (up_d.name, up_d.size)
        up_t = st.file_uploader("Separate test dataset (.csv / .pkl)", type=["csv", "pkl"], key="up_test")
        if up_t is not None and _ss("test_sig") != (up_t.name, up_t.size):
            if load_dataset("test", io.BytesIO(up_t.getvalue()), up_t.name):
                st.session_state["test_sig"] = (up_t.name, up_t.size)
        if _ss("model_error"):
            st.error(_ss("model_error"))
    p = _ss("predictor")
    st.sidebar.markdown(f"**Model:** {Path(p.source).name if p else '— not loaded'}")
    st.sidebar.markdown(f"**Dataset:** {_ss('data_name', '— not loaded')}")
    st.sidebar.markdown(f"**Test set:** {_ss('test_name', '— not loaded')}")
    return page


def need_model() -> RiskPredictor:
    p = _ss("predictor")
    if p is None:
        st.info("Load your trained model from the sidebar (**Model & datasets**) to use this page. "
                "You can also drop it into the `models/` folder before starting the app.")
        if _ss("model_error"):
            st.error(_ss("model_error"))
        st.stop()
    return p


def header(title: str, sub: str = ""):
    st.title(title)
    if sub:
        st.caption(sub)
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def ref_stats():
    d = _ss("data")
    if d is None:
        d = _ss("test")
    return d


def prob_bar(proba, title=None):
    df = pd.DataFrame({"Risk": CLASS_LIST, "Probability": proba})
    fig = px.bar(df, x="Risk", y="Probability", color="Risk", color_discrete_map=COLORS, text=df["Probability"].map("{:.1%}".format))
    fig.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%"), showlegend=False, height=340,
                      margin=dict(t=40 if title else 10, b=10), title=title)
    fig.update_traces(textposition="outside")
    return fig


def eval_source():
    """Choose the dataset used for evaluation. Returns (df, label, warning)."""
    options = {}
    if _ss("test") is not None and "Risk" in _ss("test").columns:
        options[f"Separate test set ({_ss('test_name')})"] = (_ss("test"), None)
    if _ss("data") is not None and "Risk" in _ss("data").columns:
        options[f"Original dataset ({_ss('data_name')})"] = (
            _ss("data"), "This is the original dataset. Your model was probably trained on part of it, "
                         "so these scores can be optimistic. Use a separate test set for an honest evaluation.")
    if not options:
        st.info("Upload a test dataset with a risk label (column `Risk` or `Status`) in the sidebar.")
        st.stop()
    choice = st.selectbox("Evaluate on", list(options))
    df, warn = options[choice]
    return df, choice, warn


# ------------------------------------------------------------------------- pages
def page_overview():
    header("Overview", "Model information, integrity checks and overall performance")
    p = need_model()
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Model")
        info = pd.DataFrame({"Property": list(p.describe()), "Value": [str(v) for v in p.describe().values()]})
        st.dataframe(info, hide_index=True, width="stretch")
        for n in p.notes:
            st.caption("ℹ️ " + n)
    with c2:
        st.subheader("Integrity checks")
        icon = {"ok": "✅", "warn": "⚠️", "fail": "❌"}
        for name, status, detail in p.verify(ref_stats() if ref_stats() is not None and "Risk" in ref_stats() else None):
            st.markdown(f"{icon[status]} **{name}**  \n<span style='color:#555;font-size:.88rem'>{detail}</span>", unsafe_allow_html=True)
    st.subheader("Overall performance")
    try:
        if _ss("test") is not None and "Risk" in _ss("test").columns:
            df, label = _ss("test"), "separate test set"
        elif _ss("data") is not None and "Risk" in _ss("data").columns:
            df, label = _ss("data"), "original dataset (may include training rows)"
        else:
            st.info("Load a labelled dataset to see performance.")
            return
        r = evaluate(df["Risk"], p.predict_proba(df))
        hr = high_risk_analysis(df, df["Risk"], p.predict_proba(df))
        m = st.columns(5)
        m[0].metric("Accuracy", f"{r['accuracy']:.1%}")
        m[1].metric("Macro F1", f"{r['avg']['macro']['F1']:.3f}")
        m[2].metric("ROC-AUC (macro)", f"{r['roc_auc_macro']:.3f}" if r["roc_auc_macro"] else "n/a")
        m[3].metric("High-risk recall", f"{hr['high_recall']:.1%}")
        m[4].metric("Missed high-risk", f"{hr['false_negatives']} / {hr['n_high']}")
        st.caption(f"Computed on the {label} ({r['n']:,} rows). Details are under **Model Evaluation**.")
    except Exception as e:
        st.error(f"Could not compute performance: {e}")


def page_prediction():
    header("Risk Prediction", "Enter the six clinical measurements for one patient")
    p = need_model()
    ref = ref_stats()
    med = (lambda c, d: float(ref[c].median()) if ref is not None else d)
    defaults = {"Age": med("Age", 25), "BodyTemp": 98.6, "SystolicBP": med("SystolicBP", 120),
                "DiastolicBP": med("DiastolicBP", 80), "BS": med("BS", 5.5), "HeartRate": med("HeartRate", 80)}
    with st.form("predict"):
        cols = st.columns(3)
        vals = {}
        for i, f in enumerate(RAW_FEATURES):
            lo, hi, unit = INPUT_LIMITS[f]
            is_int = f in ("Age", "SystolicBP", "DiastolicBP", "HeartRate")
            with cols[i % 3]:
                vals[f] = st.number_input(f"{f} ({unit})", min_value=float(lo) if not is_int else int(lo),
                                          max_value=float(hi) if not is_int else int(hi),
                                          value=(float(round(defaults[f], 1)) if not is_int else int(round(defaults[f]))),
                                          step=0.1 if not is_int else 1, key=f"in_{f}")
        go_btn = st.form_submit_button("Predict risk", type="primary")
    if go_btn:
        errs = [f"{f} is missing." for f, v in vals.items() if v is None or (isinstance(v, float) and np.isnan(v))]
        if not errs and vals["DiastolicBP"] >= vals["SystolicBP"]:
            errs.append("DiastolicBP must be lower than SystolicBP.")
        if errs:
            for e in errs:
                st.error(e)
        else:
            row = pd.DataFrame([vals])[RAW_FEATURES]
            st.session_state["last_pred"] = {"row": row, "proba": p.predict_proba(row)[0]}
            st.session_state.pop("shap", None)
    lp = _ss("last_pred")
    if lp is None:
        return
    row, proba = lp["row"], lp["proba"]
    k = int(proba.argmax())
    name = CLASS_NAMES[k]
    st.markdown(f'<div class="risk-card" style="background:{COLORS[name]}"><p>Predicted maternal health risk</p>'
               f'<h2>{name}</h2><p>Model confidence {proba[k]:.1%}</p></div>', unsafe_allow_html=True)
    if ref is not None:
        outside = [f for f in RAW_FEATURES if not (ref[f].min() <= row[f].iloc[0] <= ref[f].max())]
        if outside:
            st.warning("Outside the range seen in the dataset for: " + ", ".join(outside) + ". Predictions there are extrapolations.")
    m = st.columns(3)
    for i, n in enumerate(CLASS_LIST):
        m[i].metric(f"{n} probability", f"{proba[i]:.1%}")
    st.plotly_chart(prob_bar(proba), width="stretch")
    st.subheader("Explanation (SHAP)")
    if not shap_available():
        st.info("Install `shap` (`pip install shap`) to enable explanations.")
    else:
        if st.button("Explain this prediction"):
            bg = _ss("data") if _ss("data") is not None else _ss("test")
            if bg is None:
                st.warning("Load the dataset in the sidebar: SHAP needs background data.")
            else:
                with st.spinner("Computing SHAP values (about 10-30 seconds)..."):
                    try:
                        sv, base = explain_row(p, bg, row)
                        st.session_state["shap"] = (sv, base, k)
                    except Exception as e:
                        st.error(f"SHAP failed for this model: {e}")
        if _ss("shap") is not None:
            sv, base, kk = _ss("shap")
            col = CLASS_NAMES[kk]
            s = sv[col].sort_values()
            fig = go.Figure(go.Bar(x=s.values, y=[f"{f} = {row[f].iloc[0]:g}" for f in s.index], orientation="h",
                                   marker_color=["#D64545" if v > 0 else "#2F6FB3" for v in s.values]))
            fig.update_layout(title=f"Feature contributions to P({col})", height=340, margin=dict(t=50, b=10),
                              xaxis_title="SHAP value (change in probability)")
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Red pushes towards {col}, blue pushes away. Baseline P({col}) = {base[kk]:.2f}. "
                       "SHAP is approximate (KernelExplainer, sampled background).")


def page_scenarios():
    header("Scenario Testing", "Edit the table, add rows, and compare the model's actual predictions")
    p = need_model()
    if "scen" not in st.session_state:
        st.session_state["scen"] = default_scenarios(ref_stats())
    c1, c2 = st.columns([4, 1])
    c1.caption("These rows are only input combinations. No expected risk label is assumed - the results come from the model.")
    if c2.button("Reset presets"):
        st.session_state["scen"] = default_scenarios(ref_stats())
        st.session_state.pop("scen_editor", None)
        st.rerun()
    cfg = {"Scenario": st.column_config.TextColumn(required=True)}
    for f in RAW_FEATURES:
        lo, hi, unit = INPUT_LIMITS[f]
        cfg[f] = st.column_config.NumberColumn(f"{f} ({unit})", min_value=float(lo), max_value=float(hi), required=True)
    ed = st.data_editor(st.session_state["scen"], num_rows="dynamic", width="stretch", column_config=cfg, key="scen_editor")
    ed = ed.copy()
    problems = []
    if ed[RAW_FEATURES].isna().any().any() or ed["Scenario"].isna().any():
        problems.append("Some cells are empty. Fill every cell or delete the row.")
    ok = ed.dropna(subset=RAW_FEATURES + ["Scenario"])
    bad_bp = ok[ok["DiastolicBP"] >= ok["SystolicBP"]]
    if len(bad_bp):
        problems.append("DiastolicBP must be lower than SystolicBP in: " + ", ".join(bad_bp["Scenario"].astype(str)))
        ok = ok.drop(bad_bp.index)
    if ok["Scenario"].duplicated().any():
        problems.append("Scenario names must be unique.")
        ok = ok.drop_duplicates("Scenario")
    for pr in problems:
        st.error(pr)
    if ok.empty:
        st.stop()
    P = p.predict_proba(ok[RAW_FEATURES])
    res = ok.reset_index(drop=True).copy()
    res["Predicted"] = [CLASS_NAMES[i] for i in P.argmax(1)]
    for i, n in enumerate(CLASS_LIST):
        res[f"P({n})"] = P[:, i]
    st.subheader("Model predictions")
    st.dataframe(res.style.format({f"P({n})": "{:.1%}" for n in CLASS_LIST}), hide_index=True, width="stretch")
    long = pd.DataFrame({"Scenario": np.repeat(res["Scenario"].values, 3), "Risk": CLASS_LIST * len(res), "Probability": P.ravel()})
    fig = px.bar(long, x="Scenario", y="Probability", color="Risk", barmode="group", color_discrete_map=COLORS)
    fig.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%"), height=400, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Compare two scenarios")
    names = list(res["Scenario"])
    a, b = st.columns(2)
    sa = a.selectbox("Scenario A", names, index=0)
    sb = b.selectbox("Scenario B", names, index=min(1, len(names) - 1))
    ra, rb = res[res["Scenario"] == sa].iloc[0], res[res["Scenario"] == sb].iloc[0]
    cmp = pd.DataFrame({"": RAW_FEATURES + [f"P({n})" for n in CLASS_LIST],
                        sa: [ra[f] for f in RAW_FEATURES + [f"P({n})" for n in CLASS_LIST]],
                        sb: [rb[f] for f in RAW_FEATURES + [f"P({n})" for n in CLASS_LIST]]})
    cmp["Difference (B − A)"] = cmp[sb].astype(float) - cmp[sa].astype(float)
    st.dataframe(cmp.round(3), hide_index=True, width="stretch")
    st.caption(f"A → {ra['Predicted']}   |   B → {rb['Predicted']}")


def page_evaluation():
    header("Model Evaluation", "Performance on labelled data, with a focus on missed high-risk cases")
    p = need_model()
    df, label, warn = eval_source()
    if warn:
        st.warning(warn)
    proba = p.predict_proba(df)
    r = evaluate(df["Risk"], proba)
    hr = high_risk_analysis(df, df["Risk"], proba)
    m = st.columns(5)
    m[0].metric("Accuracy", f"{r['accuracy']:.2%}")
    m[1].metric("Macro precision", f"{r['avg']['macro']['Precision']:.3f}")
    m[2].metric("Macro recall", f"{r['avg']['macro']['Recall']:.3f}")
    m[3].metric("Macro F1", f"{r['avg']['macro']['F1']:.3f}")
    m[4].metric("Rows", f"{r['n']:,}")
    t1, t2, t3, t4, t5, t6 = st.tabs(["Summary", "Confusion matrix", "ROC-AUC", "Precision-recall", "High-risk focus", "Report"])
    with t1:
        pc = r["per_class"].copy()
        st.dataframe(pc.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}), hide_index=True, width="stretch")
        avg = pd.DataFrame(r["avg"]).T.reset_index().rename(columns={"index": "Average"})
        st.dataframe(avg.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}), hide_index=True, width="stretch")
        long = pc.melt(id_vars="Class", value_vars=["Precision", "Recall", "F1"], var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Class", y="Score", color="Metric", barmode="group")
        fig.update_layout(yaxis=dict(range=[0, 1.05]), height=340, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with t2:
        norm = st.radio("Show", ["Counts", "Row-normalised (recall)"], horizontal=True)
        cm = r["confusion"].astype(float)
        z = cm / cm.sum(1, keepdims=True).clip(min=1) if norm.startswith("Row") else cm
        txt = [[f"{z[i][j]:.1%}" if norm.startswith("Row") else f"{int(z[i][j])}" for j in range(3)] for i in range(3)]
        fig = go.Figure(go.Heatmap(z=z, x=CLASS_LIST, y=CLASS_LIST, text=txt, texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed", height=420, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with t3:
        if r["roc_auc_macro"] is None:
            st.info(r["curve_note"] or "ROC-AUC is not available.")
        else:
            c = st.columns(2)
            c[0].metric("ROC-AUC (one-vs-rest, macro)", f"{r['roc_auc_macro']:.4f}")
            c[1].metric("ROC-AUC (one-vs-rest, weighted)", f"{r['roc_auc_weighted']:.4f}")
            fig = go.Figure()
            for k, (fpr, tpr, auc) in r["roc"].items():
                fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{CLASS_NAMES[k]} (AUC {auc:.3f})", line=dict(color=COLORS[CLASS_NAMES[k]]))
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Chance")
            fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", height=420, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
    with t4:
        if not r["pr"]:
            st.info(r["curve_note"] or "Precision-recall curves are not available.")
        else:
            fig = go.Figure()
            for k, (rc, pr) in r["pr"].items():
                fig.add_scatter(x=rc, y=pr, mode="lines", name=f"{CLASS_NAMES[k]} (AP {r['ap'][k]:.3f})", line=dict(color=COLORS[CLASS_NAMES[k]]))
            fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", height=420, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
    with t5:
        st.markdown("A **false negative** here is a truly high-risk patient the model did not label High Risk.")
        c = st.columns(4)
        c[0].metric("High-risk recall", f"{hr['high_recall']:.1%}" if hr["n_high"] else "n/a")
        c[1].metric("Missed high-risk", f"{hr['false_negatives']} of {hr['n_high']}")
        c[2].metric("…predicted Low", hr["missed_as_low"])
        c[3].metric("False alarms (non-high → High)", hr["false_alarms"])
        if hr["false_negatives"]:
            st.dataframe(hr["fn_table"], hide_index=True, width="stretch")
            st.download_button("Download missed high-risk cases (CSV)", hr["fn_table"].to_csv(index=False), "missed_high_risk.csv")
        else:
            st.success("No high-risk cases were missed on this data.")
    with t6:
        st.code(r["report"])


def page_robustness():
    header("Robustness Testing", "How stable are predictions under small, controlled changes?")
    p = need_model()
    st.markdown('<div class="sim-banner"><b>Simulated data.</b> Every value on this page is a synthetic perturbation of the '
                'base input you choose. None of it is a real clinical observation.</div>', unsafe_allow_html=True)
    ref = ref_stats()
    scen = _ss("scen", default_scenarios(ref))
    names = ["Dataset median" if ref is not None else "Typical values"] + list(scen["Scenario"].astype(str))
    pick = st.selectbox("Base input", names)
    if pick in names[:1]:
        base0 = ({f: float(ref[f].median()) for f in RAW_FEATURES} if ref is not None
                 else {"Age": 25, "BodyTemp": 98.6, "SystolicBP": 120, "DiastolicBP": 80, "BS": 5.5, "HeartRate": 80})
    else:
        base0 = {f: float(scen[scen["Scenario"].astype(str) == pick][f].iloc[0]) for f in RAW_FEATURES}
    cols = st.columns(6)
    base = {}
    for i, f in enumerate(RAW_FEATURES):
        lo, hi, unit = INPUT_LIMITS[f]
        base[f] = cols[i].number_input(f, min_value=float(lo), max_value=float(hi), value=float(round(base0[f], 1)),
                                       step=0.1, key=f"rb_{pick}_{f}")
    if base["DiastolicBP"] >= base["SystolicBP"]:
        st.error("DiastolicBP must be lower than SystolicBP.")
        st.stop()
    b = pd.DataFrame([base])[RAW_FEATURES]
    p0 = p.predict_proba(b)[0]
    st.write(f"**Baseline prediction:** {CLASS_NAMES[int(p0.argmax())]} "
             f"(" + ", ".join(f"{n} {p0[i]:.1%}" for i, n in enumerate(CLASS_LIST)) + ")")
    sd = {f: float(ref[f].std()) if ref is not None else 1.0 for f in RAW_FEATURES}
    tab1, tab2, tab3 = st.tabs(["Sweep one feature", "Small step on each feature", "Random noise stability"])
    with tab1:
        c = st.columns(3)
        feat = c[0].selectbox("Feature to change", RAW_FEATURES, index=2)
        default_max = float(round(2 * sd[feat], 1)) or 1.0
        mx = c[1].number_input("Maximum change (±, in the feature's unit)", min_value=0.1, value=max(default_max, 0.1), step=0.5)
        npts = c[2].slider("Points per side", 3, 30, 10)
        deltas = np.linspace(-mx, mx, 2 * npts + 1)
        sw = sweep_feature(p, base, feat, deltas)
        sw = sw[(sw[feat] >= INPUT_LIMITS[feat][0]) & (sw[feat] <= INPUT_LIMITS[feat][1])]
        sw = sw[(sw["DiastolicBP"] < sw["SystolicBP"])]
        fig = go.Figure()
        for i, n in enumerate(CLASS_LIST):
            fig.add_scatter(x=sw[feat], y=sw[f"P({n})"], mode="lines+markers", name=n, line=dict(color=COLORS[n]))
        fig.add_vline(x=base[feat], line_dash="dash", line_color="grey", annotation_text="base")
        fig.update_layout(xaxis_title=f"{feat} (simulated)", yaxis=dict(range=[0, 1], tickformat=".0%"), height=400, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        flips = sw[sw["Changed vs baseline"]]
        if flips.empty:
            st.success("The predicted class never changes within this range.")
        else:
            st.warning(f"The predicted class changes in {len(flips)} of {len(sw)} simulated points. "
                       f"First change at {feat} = {flips.iloc[(flips['Change'].abs()).argmin()][feat]:.2f}.")
        st.dataframe(sw.style.format({f"P({n})": "{:.1%}" for n in CLASS_LIST}), hide_index=True, width="stretch")
    with tab2:
        st.caption("One feature at a time is moved by a small fixed step (±). Edit the steps below.")
        defaults = {"Age": 1.0, "BodyTemp": 0.5, "SystolicBP": 5.0, "DiastolicBP": 5.0, "BS": 0.5, "HeartRate": 5.0}
        steps = {}
        cc = st.columns(6)
        for i, f in enumerate(RAW_FEATURES):
            steps[f] = cc[i].number_input(f"± {f}", min_value=0.01, value=defaults[f], step=0.1, key=f"st_{f}")
        oa = one_at_a_time(p, base, steps)
        st.dataframe(oa.style.format({"Max probability shift": "{:.1%}"}), hide_index=True, width="stretch")
        fig = px.bar(oa, x="Feature", y="Max probability shift", color=oa["Change"].apply(lambda v: "increase" if v > 0 else "decrease"), barmode="group")
        fig.update_layout(yaxis_tickformat=".0%", height=320, margin=dict(t=10), legend_title="Direction")
        st.plotly_chart(fig, width="stretch")
    with tab3:
        c = st.columns(3)
        scale = c[0].slider("Noise size (fraction of each feature's std. dev.)", 0.01, 0.5, 0.10, 0.01)
        n = c[1].slider("Simulated samples", 50, 1000, 300, 50)
        seed = c[2].number_input("Random seed", 0, 10_000, 0)
        ns = noise_stability(p, base, sd, n=n, scale=scale, seed=int(seed))
        m = st.columns(2)
        m[0].metric("Same predicted class as baseline", f"{ns['same_class_rate']:.1%}")
        m[1].metric("Baseline class", CLASS_NAMES[ns["baseline_class"]])
        dist = pd.DataFrame({"Predicted": list(ns["class_counts"]), "Count": list(ns["class_counts"].values())})
        fig = px.bar(dist, x="Predicted", y="Count", color="Predicted", color_discrete_map=COLORS)
        fig.update_layout(showlegend=False, height=300, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Mean probability ± std: " + "; ".join(f"{CLASS_LIST[i]} {ns['proba_mean'][i]:.1%} ± {ns['proba_std'][i]:.1%}" for i in range(3)))


def page_dataset():
    header("Dataset Analysis", "Columns, class balance and feature distributions")
    opts = {}
    if _ss("data") is not None:
        opts[f"Original dataset ({_ss('data_name')})"] = ("data", _ss("data"))
    if _ss("test") is not None:
        opts[f"Test dataset ({_ss('test_name')})"] = ("test", _ss("test"))
    if not opts:
        st.info("Load a dataset from the sidebar (or place a .csv/.pkl in the `data/` folder).")
        st.stop()
    key = st.selectbox("Dataset", list(opts))
    slot, df = opts[key]
    st.markdown(f"**{len(df):,} rows** after cleaning/normalisation of columns. Original columns in the file: `{_ss(slot + '_cols')}`")
    for m in _ss(slot + "_msgs", []):
        st.caption("ℹ️ " + m)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Columns used")
        st.dataframe(pd.DataFrame({"Column": df.columns, "Type": [str(t) for t in df.dtypes],
                                   "Missing": df.isna().sum().values}), hide_index=True, width="stretch")
        p = _ss("predictor")
        if p is not None:
            st.caption("Order sent to the model: " + ", ".join(c for c in p.input_columns if c in RAW_FEATURES) +
                       (" (+ engineered features computed internally)" if p.engineer else ""))
        st.write(f"Duplicate rows: **{int(df.duplicated().sum())}**")
    with c2:
        if "Risk" in df.columns:
            st.subheader("Class distribution")
            cd = df["Risk"].map(CLASS_NAMES).value_counts().reindex(CLASS_LIST).fillna(0).astype(int).reset_index()
            cd.columns = ["Risk", "Count"]
            cd["Share"] = cd["Count"] / cd["Count"].sum()
            fig = px.bar(cd, x="Risk", y="Count", color="Risk", color_discrete_map=COLORS, text=cd["Share"].map("{:.1%}".format))
            fig.update_layout(showlegend=False, height=300, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("This dataset has no risk label column.")
    st.subheader("Summary statistics")
    st.dataframe(df[RAW_FEATURES].describe().T.round(2), width="stretch")
    st.subheader("Feature distributions")
    f = st.selectbox("Feature", RAW_FEATURES)
    plot_df = df.copy()
    if "Risk" in df.columns:
        plot_df["Risk"] = plot_df["Risk"].map(CLASS_NAMES)
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(plot_df, x=f, color="Risk", barmode="overlay", opacity=0.65, color_discrete_map=COLORS).update_layout(height=340, margin=dict(t=10)), width="stretch")
        b.plotly_chart(px.box(plot_df, x="Risk", y=f, color="Risk", color_discrete_map=COLORS, category_orders={"Risk": CLASS_LIST}).update_layout(height=340, showlegend=False, margin=dict(t=10)), width="stretch")
    else:
        st.plotly_chart(px.histogram(plot_df, x=f).update_layout(height=340, margin=dict(t=10)), width="stretch")
    st.subheader("Correlation")
    corr = df[RAW_FEATURES + (["Risk"] if "Risk" in df.columns else [])].corr()
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1).update_layout(height=460, margin=dict(t=10)), width="stretch")


autoload()
page = sidebar()
{"Overview": page_overview, "Risk Prediction": page_prediction, "Scenario Testing": page_scenarios,
 "Model Evaluation": page_evaluation, "Robustness Testing": page_robustness, "Dataset Analysis": page_dataset}[page]()
