# pages/Batch_Predict.py
import streamlit as st
import pandas as pd
import io
from model_loader import load_artifacts, get_unscaled_data

st.set_page_config(layout="wide", page_title="Batch Predict")

st.title("📦 Batch Predict")

# ---- Load artifacts robustly (same logic as Model Card) ----
art = load_artifacts()

if hasattr(art, "pipeline") or hasattr(art, "calibrated"):
    # new-style Artifacts namedtuple/object
    pipeline = art.pipeline            # may be a Pipeline object
    calibrated = art.calibrated        # may be None if not present
    features_saved = art.features
    threshold = art.threshold
elif isinstance(art, tuple) and len(art) == 3:
    # legacy return: (model, features, threshold)
    legacy_model, features_saved, threshold = art
    # treat legacy_model as calibrated if it has predict_proba and expects raw DataFrame
    # for safety, set pipeline=None and calibrated=legacy_model
    pipeline = None
    calibrated = legacy_model
else:
    st.error("load_artifacts() returned unexpected format. Inspect artifacts/ folder.")
    st.stop()

# Which estimator to call for probability? prefer calibrated wrapper (it returns honest probabilities).
predictor = calibrated if calibrated is not None else pipeline

if predictor is None:
    st.error("No usable model found in artifacts. Retrain or check artifacts/.")
    st.stop()

st.markdown("Upload a CSV with the feature columns (order not important). We'll reorder / impute as needed.")

uploaded = st.file_uploader("Upload CSV (columns must include the feature names)", type=["csv"])
if uploaded is None:
    st.info(f"Required features: {', '.join(features_saved)}")
    st.stop()

try:
    df_in = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read uploaded CSV: {e}")
    st.stop()

# Ensure feature columns exist. If missing, create with NaN so KNNImputer can handle it.
missing = [c for c in features_saved if c not in df_in.columns]
if missing:
    st.warning(f"Input missing {len(missing)} columns; creating them as NaN (imputer will fill). Missing: {missing}")

# Reorder columns to match training order (and add NaNs where missing)
X_batch = pd.DataFrame({c: df_in[c] if c in df_in.columns else pd.Series([pd.NA]*len(df_in)) for c in features_saved})

# Perform prediction safely:
# calibrated.predict_proba may accept DataFrame; if not, fall back to pipeline or to array transform.
def safe_predict_proba(estimator, df_features):
    """
    estimator is either a CalibratedClassifier (preferred) or a Pipeline.
    Try predict_proba(df) first; if it fails, try transforming with pipeline steps.
    """
    # 1) If estimator is pipeline and has predict_proba, prefer pipeline.predict_proba(df)
    try:
        if hasattr(estimator, "predict_proba"):
            return estimator.predict_proba(df_features)[:, 1]
    except Exception:
        pass

    # 2) If pipeline exists (art.pipeline) use its transform steps then model
    try:
        # if we have pipeline object, try to find imputer/scaler/model inside it
        if pipeline is not None:
            imputer = pipeline.named_steps.get("imputer", None)
            scaler = pipeline.named_steps.get("scaler", None)
            model = pipeline.named_steps.get("model", None)
            X_imp = imputer.transform(df_features) if imputer is not None else df_features.values
            X_trans = scaler.transform(X_imp) if scaler is not None else X_imp
            if model is not None and hasattr(model, "predict_proba"):
                return model.predict_proba(X_trans)[:, 1]
            # final fallback: pipeline.predict_proba on transformed array
            if hasattr(pipeline, "predict_proba"):
                return pipeline.predict_proba(df_features)[:, 1]
    except Exception:
        pass

    # 3) Last resort: try estimator.predict_proba on numpy array
    try:
        return estimator.predict_proba(df_features.values)[:, 1]
    except Exception as e:
        raise RuntimeError(f"Could not call predict_proba on the model: {e}")

# compute probabilities
try:
    proba = safe_predict_proba(predictor, X_batch)
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

# build output
out = df_in.copy()  # preserve original uploaded columns for user convenience
out["predicted_probability"] = proba
out["predicted_label"] = (proba >= threshold).astype(int)

st.success(f"Predicted {len(out)} rows. Using threshold={threshold:.3f}")

# Show small preview and counts
st.dataframe(out.head(50))
st.write("Prediction counts:")
st.write(out["predicted_label"].value_counts())

# Offer CSV download
csv_bytes = out.to_csv(index=False).encode("utf-8")
st.download_button("Download predictions CSV", data=csv_bytes, file_name="batch_predictions.csv", mime="text/csv")