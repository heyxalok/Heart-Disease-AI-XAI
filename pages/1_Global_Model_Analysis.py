# AI Project/pages/1_Global_Model_Analysis.py
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from typing import Optional, Tuple, Dict, Any

from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

# Import model helpers from your project
# load_and_prepare_data, train_models, load_artifacts, create_explainer, get_unscaled_data, _unwrap_pipeline
from model_loader import load_and_prepare_data, train_models, load_artifacts

st.set_page_config(layout="wide", page_title="Global Model Analysis", initial_sidebar_state="auto")

st.title("📊 Global Model Analysis — Leaderboard · Diagnostics · Fairness · Cost Analysis")

# ---------------------------
# Helper: robust artifact loader
# ---------------------------
def safe_load_artifacts():
    """
    Handles multiple possible signatures of load_artifacts():
     - may return (model, features, threshold)
     - or a namedtuple with attributes pipeline/calibrated/features/threshold/leaderboard
     - or a tuple (tuned_pipeline, calibrated_wrapper, threshold, leaderboard)
    We normalize to a dict with keys: pipeline, calibrated, features, threshold, leaderboard
    """
    try:
        res = load_artifacts()
    except Exception as e:
        st.warning("No pre-saved artifacts found — training will occur if you proceed.")
        return None

    # If it's a dict-like or has attributes
    out = {"pipeline": None, "calibrated": None, "features": None, "threshold": None, "leaderboard": None}
    # Namedtuple / object with attributes
    if hasattr(res, "__dict__") or hasattr(res, "_asdict"):
        # try attribute access
        for k in out.keys():
            if hasattr(res, k):
                out[k] = getattr(res, k)
    # If it is a tuple/list
    if out["pipeline"] is None and isinstance(res, (tuple, list)):
        if len(res) == 3:
            out["calibrated"] = res[0]
            out["features"] = res[1]
            out["threshold"] = res[2]
            out["pipeline"] = None
        elif len(res) == 4:
            out["pipeline"] = res[0]
            out["calibrated"] = res[1]
            out["threshold"] = res[2]
            out["leaderboard"] = res[3]
    # If calibrated exists but pipeline missing and calibrated is CalibratedClassifierCV, try to unwrap
    if out["pipeline"] is None and out["calibrated"] is not None:
        try:
            base = getattr(out["calibrated"], "base_estimator", None) or getattr(out["calibrated"], "estimator", None)
            if base is not None:
                out["pipeline"] = base
        except Exception:
            pass

    return out

# ---------------------------
# Load data & model (or train)
# ---------------------------
with st.spinner("Loading data and model artifacts..."):
    X_train, X_test, y_train, y_test, pipe_base, feature_names = load_and_prepare_data(".")
    artifacts = safe_load_artifacts()
    leaderboard = None
    pipeline = None
    calibrated = None
    threshold = None
    features = feature_names

    if artifacts:
        pipeline = artifacts.get("pipeline", None)
        calibrated = artifacts.get("calibrated", None)
        threshold = artifacts.get("threshold", None)
        leaderboard = artifacts.get("leaderboard", None)
        if artifacts.get("features", None) is not None:
            features = artifacts.get("features")
    else:
        pipeline = None
        calibrated = None
        threshold = None
        leaderboard = None

    # If nothing saved, optionally train now (defer heavy work until user allows)
    if pipeline is None and calibrated is None:
        st.info("No saved models found. Click 'Train models now' to run model selection and calibration (may take a few minutes).")
        if st.button("Train models now"):
            with st.spinner("Training models (RandomizedSearchCV + calibration) — this will take a minute or two..."):
                tuned_pipeline, calibrated_wrapper, best_threshold, results = train_models(X_train, y_train, features)
                pipeline = tuned_pipeline
                calibrated = calibrated_wrapper
                threshold = best_threshold
                leaderboard = results
                st.success("Training complete and artifacts saved.")
        else:
            st.stop()

# Safety defaults
if threshold is None:
    threshold = 0.5

# ---------------------------
# robust predict_proba function
# ---------------------------
def predict_proba_for_df(df: pd.DataFrame, batch_size: int = 500) -> np.ndarray:
    """
    Return class-1 probabilities for rows in df. Works whether we have:
      - calibrated wrapper (with predict_proba)
      - or pipeline (imputer+scaler+model)
    This function supports DataFrame input and does batched predictions for memory.
    """
    if calibrated is not None:
        try:
            return calibrated.predict_proba(df)[:, 1]
        except Exception:
            pass

    if pipeline is not None:
        # pipeline expected to be a sklearn Pipeline
        try:
            from sklearn.calibration import CalibratedClassifierCV
            _pipe = pipeline
            # If pipeline itself is a CalibratedClassifierCV instance, unwrap if possible
            if isinstance(pipeline, CalibratedClassifierCV):
                base = getattr(pipeline, "base_estimator", None) or getattr(pipeline, "estimator", None)
                _pipe = base if base is not None else pipeline

            imputer = _pipe.named_steps.get("imputer", None)
            scaler = _pipe.named_steps.get("scaler", None)
            model = _pipe.named_steps.get("model", None)

            n = len(df)
            res = []
            for i in range(0, n, batch_size):
                chunk = df.iloc[i:i+batch_size]
                if imputer is not None:
                    X_imp = imputer.transform(chunk)
                else:
                    X_imp = chunk.values
                if scaler is not None:
                    X_trans = scaler.transform(X_imp)
                else:
                    X_trans = X_imp
                res.append(model.predict_proba(X_trans)[:, 1])
            return np.concatenate(res, axis=0)
        except Exception:
            pass

    # As a last resort, try calibrated from artifacts dict
    try:
        if artifacts and artifacts.get("calibrated", None) is not None:
            return artifacts["calibrated"].predict_proba(df)[:, 1]
    except Exception:
        pass
    raise RuntimeError("No usable model/predict_proba available. Check artifacts or train the models.")

# ---------------------------
# Top-level diagnostics: Leaderboard, ROC/PR, confusion matrix
# ---------------------------
st.subheader("Leaderboard (CV AUC)")
if leaderboard:
    for name, info in sorted(leaderboard.items(), key=lambda kv: -kv[1].get("cv_auc", 0)):
        st.write(f"- **{name}** — CV AUC: {info.get('cv_auc', 0):.3f}")

# compute test-set probabilities
with st.spinner("Computing test-set probabilities..."):
    proba = predict_proba_for_df(X_test)
pred = (proba >= threshold).astype(int)

st.subheader("ROC & Precision-Recall")
fpr, tpr, _ = roc_curve(y_test, proba)
roc_auc = auc(fpr, tpr)
prec, rec, _ = precision_recall_curve(y_test, proba)

col1, col2 = st.columns(2)
with col1:
    fig1 = plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve"); plt.legend()
    st.pyplot(fig1); plt.close(fig1)

with col2:
    fig2 = plt.figure(figsize=(6,4))
    plt.plot(rec, prec)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve")
    st.pyplot(fig2); plt.close(fig2)

st.subheader("Confusion Matrix & Classification Report (test set)")
cm = confusion_matrix(y_test, pred)
fig3 = plt.figure(figsize=(5,4))
plt.imshow(cm, cmap="Blues", interpolation='nearest')
plt.colorbar()
plt.xticks([0,1],["Pred Low","Pred High"])
plt.yticks([0,1],["Actual Low","Actual High"])
for (i,j),v in np.ndenumerate(cm):
    color = "white" if v > cm.max()/2 else "black"
    plt.text(j,i,int(v),ha="center",va="center",color=color,fontsize=12)
st.pyplot(fig3); plt.close(fig3)
st.text(classification_report(y_test, pred, digits=3))

st.divider()

# ---------------------------
# PDP & ICE (reactive + cached)
# ---------------------------
st.subheader("Global Explanations — PDP & ICE (fast & reactive)")
st.markdown("Partial Dependence (PDP) = average predicted risk as a feature varies. ICE = individual conditional lines.")

numeric_candidates = [c for c in feature_names if pd.api.types.is_numeric_dtype(X_test[c])]
preferred = [f for f in ["age","trestbps","chol","thalach","oldpeak"] if f in numeric_candidates]
feature_options = preferred + [c for c in numeric_candidates if c not in preferred]

colA, colB, colC = st.columns([2,2,1])
with colA:
    feat = st.selectbox("Numeric feature for PDP/ICE", feature_options, index=0)
with colB:
    # let user control the percentile window for the grid (more flexible than fixed 1-99)
    p_lo, p_hi = st.slider("Grid percentile range (lo, hi)", 0, 100, (1, 99))
    grid_points = st.slider("Grid points", 8, 60, 20)
with colC:
    show_ice = st.checkbox("Show ICE", value=True)
    ice_sample = st.number_input("ICE sample size", min_value=5, max_value=200, value=25, step=5)

@st.cache_data(show_spinner=False)
def _predict_proba_batched_cached(df: pd.DataFrame, batch_size: int = 500) -> np.ndarray:
    # simple wrapper to reuse predict_proba_for_df with caching across identical inputs
    return predict_proba_for_df(df, batch_size=batch_size)

@st.cache_data(show_spinner=False)
def compute_pdp_ice_cached(X_df: pd.DataFrame, feature_name: str, lo_pct: int, hi_pct: int,
                           grid_points: int, sample_for_pdp: Optional[int], sample_ice_n: Optional[int],
                           random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    """
    Cached PDP/ICE computation. Accepts full DataFrame X_df and parameters and returns
    (grid_values, pdp_vals, ice_lines_or_none, elapsed_seconds).
    """
    t0 = time.time()
    X_base = X_df.reset_index(drop=True).copy()
    n = len(X_base)
    if sample_for_pdp is None:
        sample_for_pdp = min(n, 200)
    if sample_for_pdp < n:
        rng = np.random.RandomState(random_state)
        pdp_idx = rng.choice(n, sample_for_pdp, replace=False)
        X_pdp_base = X_base.iloc[pdp_idx].reset_index(drop=True)
    else:
        X_pdp_base = X_base

    vals = X_base[feature_name].dropna()
    lo, hi = np.nanpercentile(vals, lo_pct), np.nanpercentile(vals, hi_pct)
    if lo == hi:
        grid = np.array([lo])
    else:
        grid = np.linspace(lo, hi, grid_points)

    # Build repeated blocks for PDP
    blocks = []
    for v in grid:
        tmp = X_pdp_base.copy()
        tmp[feature_name] = v
        blocks.append(tmp)
    big_df = pd.concat(blocks, ignore_index=True)
    probs_big = _predict_proba_batched_cached(big_df, batch_size=500)
    probs_big = probs_big.reshape(len(grid), -1)
    pdp_vals = probs_big.mean(axis=1)

    ice_lines = None
    if sample_ice_n and sample_ice_n > 0:
        rng2 = np.random.RandomState(random_state + 1)
        ice_n = min(sample_ice_n, n)
        pick = rng2.choice(n, ice_n, replace=False)
        blocks_ice = []
        for v in grid:
            tmp = X_base.iloc[pick].copy()
            tmp[feature_name] = v
            blocks_ice.append(tmp)
        ice_df = pd.concat(blocks_ice, ignore_index=True)
        probs_ice_big = _predict_proba_batched_cached(ice_df, batch_size=500)
        probs_ice_big = probs_ice_big.reshape(len(grid), ice_n)
        ice_lines = probs_ice_big.T  # (ice_n, m)
    elapsed = time.time() - t0
    return grid, pdp_vals, ice_lines, elapsed

# call cached computation
with st.spinner("Computing PDP / ICE — cached (may take a few seconds on first run)..."):
    sample_for_pdp = min(250, len(X_test))
    grid_vals, pdp_vals, ice_lines, elapsed = compute_pdp_ice_cached(X_test, feat, p_lo, p_hi,
                                                                     grid_points, sample_for_pdp,
                                                                     (ice_sample if show_ice else 0))
st.write(f"Computed in {elapsed:.2f}s (cached results used where available).")
fig = plt.figure(figsize=(8,4))
ax = fig.add_subplot(111)
if ice_lines is not None and show_ice:
    for line in ice_lines:
        ax.plot(grid_vals, line, color="gray", alpha=0.35, linewidth=0.8)
ax.plot(grid_vals, pdp_vals, color="crimson", linewidth=2.2, label="PDP (mean)")
ax.fill_between(grid_vals, pdp_vals, alpha=0.12, color="crimson")
ax.set_xlabel(feat); ax.set_ylabel("Predicted risk P(y=1)")
ax.set_title(f"PDP & ICE — {feat}")
ax.grid(alpha=0.2); ax.legend()
st.pyplot(fig); plt.close(fig)

st.divider()

# ---------------------------
# Interactive Fairness & Bias Audit
# ---------------------------
st.subheader("⚖️ Interactive Fairness & Bias Audit")
st.markdown("Select a grouping variable (e.g., `sex`) to compare model performance across subgroups. Shows side-by-side confusion matrices and per-group metrics.")

# Candidate grouping columns: categorical columns or 'Make bins' option
cat_candidates = [c for c in feature_names if not pd.api.types.is_numeric_dtype(X_test[c])]
numeric_candidates = [c for c in feature_names if pd.api.types.is_numeric_dtype(X_test[c])]

group_choice = st.selectbox("Group by (categorical) or 'Make bins' for numeric", ["sex", "cp", "Make bins (numeric)"] + [c for c in cat_candidates if c not in ("sex","cp")])

bin_col = None
if group_choice == "Make bins (numeric)":
    bin_col = st.selectbox("Pick numeric column to bin", numeric_candidates)
    nbins = st.slider("Number of bins", 2, 8, 3)
    edges = np.nanpercentile(X_test[bin_col].dropna(), np.linspace(0, 100, nbins+1))
    binned = pd.cut(X_test[bin_col], bins=np.unique(edges), include_lowest=True)
    X_test_grouped = X_test.copy()
    X_test_grouped["_group"] = binned.astype(str).fillna("missing")
    group_key = "_group"
else:
    X_test_grouped = X_test.copy()
    X_test_grouped["_group"] = X_test_grouped[group_choice].astype(str).fillna("missing")
    group_key = "_group"

unique_groups = list(X_test_grouped[group_key].unique())
unique_groups = sorted([g for g in unique_groups if g != "nan"], key=lambda x: str(x))
show_groups = st.multiselect("Select groups to compare (max 4)", unique_groups, default=unique_groups[:2])
if not show_groups:
    st.info("Pick at least two groups to compare (e.g., 0 and 1 for sex).")
else:
    show_groups = show_groups[:4]
    group_results: Dict[str, Dict[str, Any]] = {}
    for g in show_groups:
        mask = (X_test_grouped[group_key].astype(str) == str(g))
        cnt = mask.sum()
        if cnt == 0:
            group_results[g] = {"support": 0}
            continue
        Xg = X_test_grouped.loc[mask, feature_names]
        yg = y_test.loc[mask].reset_index(drop=True)
        proba_g = predict_proba_for_df(Xg)
        pred_g = (proba_g >= threshold).astype(int)
        cmg = confusion_matrix(yg, pred_g, labels=[0,1])
        TN, FP = cmg[0,0], cmg[0,1]
        FN, TP = cmg[1,0], cmg[1,1]
        support = int(yg.shape[0])
        prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        rec = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        fnr = FN / (FN + TP) if (FN + TP) > 0 else 0.0
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0.0
        group_results[g] = {"cm": cmg, "TN":TN, "FP":FP, "FN":FN, "TP":TP, "precision":prec, "recall":rec, "f1":f1, "support":support, "fnr":fnr, "fpr":fpr}

    # Display side-by-side confusion matrices
    n = len(show_groups)
    cols = st.columns(n)
    for i,g in enumerate(show_groups):
        with cols[i]:
            res = group_results[g]
            st.markdown(f"**Group: {g} (n={res.get('support',0)})**")
            if res.get("support",0) == 0:
                st.write("No rows.")
                continue
            cmg = res["cm"]
            fig = plt.figure(figsize=(3.5,3))
            plt.imshow(cmg, cmap="plasma", interpolation='nearest')
            plt.colorbar()
            plt.xticks([0,1], ["Pred Low","Pred High"])
            plt.yticks([0,1], ["Actual Low","Actual High"])
            for (ii,jj),v in np.ndenumerate(cmg):
                color = "white" if v > cmg.max()/2 else "black"
                plt.text(jj, ii, int(v), ha="center", va="center", color=color, fontsize=12)
            plt.title(f"{group_choice} = {g}")
            st.pyplot(fig); plt.close(fig)
            st.write(f"Precision: **{res['precision']:.3f}**, Recall: **{res['recall']:.3f}**, F1: **{res['f1']:.3f}**")
            st.write(f"FNR: **{res['fnr']:.3f}**, FPR: **{res['fpr']:.3f}**")

    # Tabular comparison
    rows = []
    for g in show_groups:
        r = group_results[g]
        rows.append({"group": g, "support": r.get("support",0), "precision": r.get("precision", np.nan), "recall": r.get("recall", np.nan), "f1": r.get("f1", np.nan), "fnr": r.get("fnr", np.nan), "fpr": r.get("fpr", np.nan)})
    df_groups = pd.DataFrame(rows).set_index("group")
    st.subheader("Group metrics comparison")
    st.dataframe(df_groups.style.format("{:.3f}"))

    # Quick deltas
    if len(show_groups) >= 2:
        a, b = show_groups[0], show_groups[1]
        ra, rb = group_results[a], group_results[b]
        delta_fnr = ra.get("fnr",0) - rb.get("fnr",0)
        delta_fpr = ra.get("fpr",0) - rb.get("fpr",0)
        delta_rec = ra.get("recall",0) - rb.get("recall",0)
        st.markdown("**Quick deltas (first group - second group):**")
        st.write(f"- ΔFNR = {delta_fnr:.3f} ({delta_fnr*100:.1f}%)")
        st.write(f"- ΔFPR = {delta_fpr:.3f} ({delta_fpr*100:.1f}%)")
        st.write(f"- ΔRecall = {delta_rec:.3f} ({delta_rec*100:.1f}%)")
        st.markdown("Interpretation: e.g., a positive ΔFNR means the first group suffers more missed positives.")

st.divider()

# ---------------------------
# Interactive Cost-Benefit & Threshold Analysis
# ---------------------------
st.subheader("⚖️ Cost–Benefit & Threshold Analysis (Interactive)")
st.markdown(
    "Set relative costs for False Negatives (missed disease) and False Positives (unnecessary follow-up). "
    "The page computes the threshold that minimizes total expected cost on the test set and optionally finds an OOF-derived threshold from the training folds (recommended)."
)

col1, col2, col3 = st.columns([2,2,1])
with col1:
    cost_fn = st.slider("Cost of False Negative (missed disease)", min_value=1.0, max_value=100.0, value=10.0, step=1.0)
with col2:
    cost_fp = st.slider("Cost of False Positive (unneeded follow-up)", min_value=0.1, max_value=50.0, value=1.0, step=0.1)
with col3:
    n_grid = st.selectbox("Grid points", [41, 51, 81, 101], index=1)

# Vectorized cost computation across thresholds (test set)
ths = np.linspace(0.0, 1.0, n_grid)
y_arr = np.asarray(y_test)
proba_arr = np.asarray(proba)

# Pred matrix: (n_samples, n_thresholds)
pred_matrix = proba_arr[:, None] >= ths[None, :]

y_pos = (y_arr == 1)[:, None]
y_neg = (y_arr == 0)[:, None]

TP = np.sum(pred_matrix & y_pos, axis=0)
FP = np.sum(pred_matrix & y_neg, axis=0)
FN = np.sum((~pred_matrix) & y_pos, axis=0)
TN = np.sum((~pred_matrix) & y_neg, axis=0)

total_cost = cost_fn * FN + cost_fp * FP
min_idx = int(np.nanargmin(total_cost))
opt_thr = float(ths[min_idx])
opt_cost = float(total_cost[min_idx])

st.write(f"**Optimal threshold (min total cost on test set):** `{opt_thr:.3f}`  —  **Total cost** = {opt_cost:.1f}")
st.write(f"Model saved threshold = `{threshold:.3f}` (for comparison)")

# OOF-based threshold option (recommended)
use_oof = st.checkbox("Compute OOF-derived threshold from training folds (recommended for robust thresholding)", value=False)
oof_thr = None
oof_cost = None
if use_oof:
    with st.spinner("Computing OOF probabilities on training data (this runs a 5-fold pass over train set)..."):
        # compute OOF probabilities using current tuned pipeline (pipeline variable expected set)
        try:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof_proba = np.zeros(len(X_train))
            for train_idx, val_idx in skf.split(X_train, y_train):
                p_clone = clone(pipeline) if pipeline is not None else clone(pipe_base)
                # fit on training folds (note: pipeline should have been tuned already; if it's not tuned, this still fits)
                p_clone.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                # make val predictions (DataFrame)
                Xval = X_train.iloc[val_idx]
                # Use transform pipeline logic similar to predict_proba_for_df
                # We'll rely on pipeline.predict_proba if available
                try:
                    oof_proba[val_idx] = p_clone.predict_proba(Xval)[:, 1]
                except Exception:
                    # fallback to manual pipeline steps if p_clone is pipeline with named steps
                    oof_proba[val_idx] = predict_proba_for_df(Xval, batch_size=200)
            # now compute cost vs threshold on OOF probs (same cost weights)
            oof_proba_arr = oof_proba
            pred_matrix_oof = oof_proba_arr[:, None] >= ths[None, :]
            y_train_arr = np.asarray(y_train)
            y_pos_train = (y_train_arr == 1)[:, None]
            y_neg_train = (y_train_arr == 0)[:, None]
            TP_o = np.sum(pred_matrix_oof & y_pos_train, axis=0)
            FP_o = np.sum(pred_matrix_oof & y_neg_train, axis=0)
            FN_o = np.sum((~pred_matrix_oof) & y_pos_train, axis=0)
            total_cost_o = cost_fn * FN_o + cost_fp * FP_o
            min_idx_o = int(np.nanargmin(total_cost_o))
            oof_thr = float(ths[min_idx_o])
            oof_cost = float(total_cost_o[min_idx_o])
            st.success(f"Computed OOF threshold = {oof_thr:.3f} (OOF total cost = {oof_cost:.1f})")
        except Exception as e:
            st.error(f"Failed to compute OOF threshold: {e}")
            use_oof = False

# Plot cost vs threshold
fig = plt.figure(figsize=(8,3.6))
plt.plot(ths, total_cost, label="Total cost (test set)", linewidth=2)
plt.axvline(opt_thr, color="green", linestyle="--", label=f"Opt thr (test) = {opt_thr:.3f}")
plt.axvline(threshold, color="orange", linestyle=":", label=f"Saved thr = {threshold:.3f}")
if use_oof and (oof_thr is not None):
    plt.axvline(oof_thr, color="purple", linestyle="-.", label=f"OOF thr = {oof_thr:.3f}")
plt.xlabel("Threshold"); plt.ylabel("Total cost (on test set)")
plt.title("Total expected cost vs Decision threshold")
plt.legend(); plt.grid(alpha=0.2)
st.pyplot(fig); plt.close(fig)

# Confusion matrix & metrics at optimal threshold (test)
opt_pred = (proba_arr >= opt_thr).astype(int)
cm_opt = confusion_matrix(y_arr, opt_pred)
figc = plt.figure(figsize=(4,3))
plt.imshow(cm_opt, cmap="Reds", interpolation="nearest")
plt.title(f"Confusion matrix @ opt thr {opt_thr:.3f}")
plt.colorbar()
plt.xticks([0,1], ["Pred Low","Pred High"])
plt.yticks([0,1], ["Actual Low","Actual High"])
for (i,j),v in np.ndenumerate(cm_opt):
    color = "white" if v > cm_opt.max()/2 else "black"
    plt.text(j,i,int(v),ha="center",va="center",color=color,fontsize=12)
st.pyplot(figc); plt.close(figc)

acc_opt = accuracy_score(y_arr, opt_pred)
prec_opt = precision_score(y_arr, opt_pred, zero_division=0)
rec_opt = recall_score(y_arr, opt_pred, zero_division=0)
f1_opt  = f1_score(y_arr, opt_pred, zero_division=0)
st.write(f"Optimal-threshold metrics — Accuracy: **{acc_opt:.3f}**, Precision: **{prec_opt:.3f}**, Recall: **{rec_opt:.3f}**, F1: **{f1_opt:.3f}**")

# Compare to saved threshold
saved_pred = (proba_arr >= threshold).astype(int)
acc_saved = accuracy_score(y_arr, saved_pred)
prec_saved = precision_score(y_arr, saved_pred, zero_division=0)
rec_saved = recall_score(y_arr, saved_pred, zero_division=0)
f1_saved = f1_score(y_arr, saved_pred, zero_division=0)
st.write(f"Saved-threshold metrics — Accuracy: **{acc_saved:.3f}**, Precision: **{prec_saved:.3f}**, Recall: **{rec_saved:.3f}**, F1: **{f1_saved:.3f}**")

if use_oof and (oof_thr is not None):
    st.write(f"OOF-threshold metrics (measured on OOF predictions): OOF thr = **{oof_thr:.3f}** — OOF estimated cost = **{oof_cost:.1f}**.")
    if st.button("Save OOF threshold as model threshold (overwrite)"):
        try:
            import joblib, os
            os.makedirs("artifacts", exist_ok=True)
            joblib.dump(float(oof_thr), "artifacts/threshold.joblib")
            st.success(f"Saved OOF threshold {oof_thr:.3f} to artifacts/threshold.joblib. Reload app to use it.")
        except Exception as e:
            st.error(f"Failed to save threshold: {e}")

st.markdown(
    "- Moving the threshold **left** increases sensitivity (reduces FN) while increasing FP.\n"
    "- The cost-optimized threshold trades FN vs FP explicitly according to the sliders above.\n"
    "- OOF-derived threshold is more robust (picked from cross-validated held-out probabilities) and usually recommended."
)

st.write("---")
st.caption("Cost-aware thresholding converts statistical outputs into decision-optimal policies — great discussion point for demo.")

# End of page