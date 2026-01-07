# pages/2_Explore_Data.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from model_loader import load_and_prepare_data, get_unscaled_data

st.set_page_config(layout="wide", page_title="Explore the Data")

st.title("🧭 Explore the Data")
# Load data once
@st.cache_data(show_spinner=False)
def _load_data():
    X = get_unscaled_data()
    try:
        # load_and_prepare_data returns (X_train, X_test, y_train, y_test, pipe_base, features)
        _, _, _, _, _, features = load_and_prepare_data(".")
    except Exception:
        features = X.columns.tolist()
    return X, features

X_all, feature_list = _load_data()

rows, cols = X_all.shape
st.caption(f"Rows: {rows:,}, Features: {cols}")

st.markdown("---")

# ---------------- Missingness ----------------
st.subheader("Missingness")
missing_frac = X_all.isna().mean().sort_values(ascending=False)

col_left, col_right = st.columns([4, 1])
with col_left:
    fig_miss, ax_miss = plt.subplots(figsize=(12, 3.2))
    ax_miss.bar(missing_frac.index, missing_frac.values, edgecolor="none")
    ax_miss.set_ylim(0, 1)
    ax_miss.set_ylabel("Fraction missing", fontsize=10)
    ax_miss.set_xticks(range(len(missing_frac.index)))
    ax_miss.set_xticklabels(missing_frac.index, rotation=45, ha="right", fontsize=9)
    ax_miss.grid(axis="y", linestyle=":", alpha=0.6)
    fig_miss.tight_layout()
    st.pyplot(fig_miss)
with col_right:
    st.write(missing_frac.to_frame("missing_frac").style.format("{:.1%}"))

st.markdown("---")

# ---------------- Distributions ----------------
st.subheader("Distributions")
st.write("Choose a feature to view a large histogram.")

feature = st.selectbox("Select feature", feature_list, index=feature_list.index("age") if "age" in feature_list else 0)
series = X_all[feature].dropna()
bins = min(40, max(10, int(np.sqrt(max(1, len(series))))))

fig_hist, ax_hist = plt.subplots(figsize=(12, 6))
ax_hist.hist(series, bins=bins, edgecolor="black", linewidth=0.4)
ax_hist.set_xlabel(feature, fontsize=12)
ax_hist.set_ylabel("count", fontsize=12)
ax_hist.set_title(f"Distribution of `{feature}`", fontsize=14)
# add bold black border like screenshot
for spine in ax_hist.spines.values():
    spine.set_edgecolor("black")
    spine.set_linewidth(1.0)
fig_hist.tight_layout()
st.pyplot(fig_hist)

st.markdown("---")

# ---------------- Correlations ----------------
st.subheader("Correlations")
st.write("Pearson correlation matrix (numeric features only). Use the checkboxes to choose how you'd like to view the correlations.")

# compute correlations (numeric only)
corr = X_all.corr(numeric_only=True)

# user controls to avoid accidental duplication
show_table = st.checkbox("Show styled correlation table (compact)", value=True)
show_heatmap = st.checkbox("Show large annotated heatmap", value=True)

if show_table:
    # styled interactive DataFrame (compact)
    st.dataframe(corr.style.background_gradient(axis=None).format("{:.6f}"), height=300)

if show_heatmap:
    # annotated heatmap using matplotlib (single high-quality image)
    fig_heat, ax_heat = plt.subplots(figsize=(11, 8))
    im = ax_heat.imshow(corr.values, interpolation='nearest', cmap="Blues", vmin=-1, vmax=1)
    ax_heat.set_xticks(np.arange(len(corr.columns)))
    ax_heat.set_yticks(np.arange(len(corr.index)))
    ax_heat.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax_heat.set_yticklabels(corr.index)
    # annotate with two-digit values and contrasting color
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            val = corr.iat[i, j]
            txt = f"{val:.2f}"
            txt_color = "white" if abs(val) > 0.55 else "black"
            ax_heat.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=9)
    cbar = fig_heat.colorbar(im, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=10)
    fig_heat.tight_layout()
    st.pyplot(fig_heat)

st.markdown("---")

# ---------------- Preview & Download ----------------
st.subheader("Preview & Export")
st.write("Preview of the raw (unscaled) data. You can download the full dataset as CSV.")
st.dataframe(X_all.head(12))

@st.cache_data
def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")

csv_bytes = to_csv_bytes(X_all)
st.download_button("Download dataset (CSV)", data=csv_bytes, file_name="heart_data_unscaled.csv", mime="text/csv")

st.markdown("""
---
**Notes**
- The UCI heart datasets often have many missing values in `ca` and `thal`.  
- Use the Correlations view to spot potentially collinear features before modelling.
""")