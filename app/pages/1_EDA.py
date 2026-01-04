import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.model_utils import load_dataset
from app.constants import METRIC_LABELS

# --- INITIAL CONFIGURATION ---
st.set_page_config( page_icon="📊", layout="wide")
st.title("Exploratory data analysis (EDA)")
st.markdown("Statistical dissection of structural differences between human and synthetic language.")

# 1. Load and Preprocess Data
df = load_dataset().copy()
# Map numeric labels to text labels for better visualization
df["class"] = df["label"].map({0: "Human", 1: "AI"})
numeric_cols = [c for c in METRIC_LABELS.keys() if c in df.columns]

# --- SECTION 1: GENERAL SUMMARY (KPIs) ---
st.subheader("1. Dataset summary")
col1, col2, col3 = st.columns(3)
col1.metric("Total articles", len(df))
col2.metric("Human texts", len(df[df['label']==0]))
col3.metric("Synthetic texts", len(df[df['label']==1]))
# --- SECTION 2: DISTRIBUTION ANALYSIS (NORMALITY) ---
st.divider()
st.subheader("2. Distributions: Do they follow a normal curve?")
st.markdown("We analyze the shape of the data. Compare histograms to see if the curves overlap (hard to distinguish) or separate.")

col_dist1, col_dist2 = st.columns([1, 3])

with col_dist1:
    metric_dist = st.selectbox(
        "Select metric:", 
        numeric_cols, 
        index=numeric_cols.index("sent_len_std") if "sent_len_std" in numeric_cols else 0,
        format_func=lambda x: METRIC_LABELS.get(x, x),
        key="dist_select"
    )
    st.info("💡 **Tip:** Look for graphs where the orange and blue colors are widely separated.")

with col_dist2:
    # Histogram with KDE (density estimation) to visualize the "bell curve"
    fig_hist = px.histogram(
        df, 
        x=metric_dist, 
        color="class", 
        barmode="overlay", # Overlay to compare distinct groups
        marginal="box",    # Adds a boxplot on top to visualize outliers
        opacity=0.6,
        color_discrete_map={"Human": "#1f77b4", "AI": "#ff7f0e"},
        title=f"Histogram + Density: {METRIC_LABELS.get(metric_dist, metric_dist)}"
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# --- SECTION 3: BIVARIATE ANALYSIS (SCATTER PLOT) ---
st.divider()
st.subheader("3. Bivariate separability (Scatter plot)")
st.markdown("Cross two variables to find patterns. If you see distinct clusters of colors, you have found a winning combination.")

col_bi1, col_bi2 = st.columns([1, 3])

with col_bi1:
    x_axis = st.selectbox("X Axis", numeric_cols, index=0, format_func=lambda x: METRIC_LABELS.get(x, x))
    y_axis = st.selectbox("Y Axis", numeric_cols, index=1, format_func=lambda x: METRIC_LABELS.get(x, x))

with col_bi2:
    fig_scatter = px.scatter(
        df.sample(min(1000, len(df)), random_state=42), # Sample for performance optimization
        x=x_axis, 
        y=y_axis, 
        color="class",
        opacity=0.6,
        color_discrete_map={"Human": "#1f77b4", "AI": "#ff7f0e"},
        title=f"Cross: {METRIC_LABELS.get(x_axis, x_axis)} vs {METRIC_LABELS.get(y_axis, y_axis)}",
        hover_data=["word_count"]
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- SECTION 4: CORRELATIONS (FULL WIDTH) ---
st.divider()
st.subheader("4. Correlation matrix")
st.markdown("Heatmap to identify linear relationships between variables. High correlation suggests information redundancy.")

corr_cols_sel = st.multiselect("Variables:", numeric_cols, default=["reading_ease", "lexical_diversity", "sent_len_std", "word_count"])

if len(corr_cols_sel) > 1:
    fig_corr = px.imshow(
        df[corr_cols_sel].corr(), 
        text_auto=".2f", 
        aspect="auto",
        color_continuous_scale="RdBu_r", 
        title="Pearson correlation matrix"
    )
    st.plotly_chart(fig_corr, use_container_width=True)
else:
    st.warning("Select at least 2 variables to correlate.")

# --- SECTION 5: STYLISTIC FOOTPRINT (RADAR CHART - FULL WIDTH) ---
st.divider()
st.subheader("5. Average Footprint (Radar)")
st.markdown("Comparison of the normalized 'average profile'. Allows you to see at a glance in which dimensions AI dominates (orange shape) vs Human (blue shape).")

# Quick normalization for radar chart scaling
df_norm = df.copy()
radar_feats = ["lexical_diversity", "sent_len_std", "reading_ease", "adj_ratio", "stopword_ratio"]
radar_feats = [c for c in radar_feats if c in df.columns]

for c in radar_feats:
    min_val = df[c].min()
    max_val = df[c].max()
    if max_val != min_val:
        df_norm[c] = (df[c] - min_val) / (max_val - min_val)
    else:
        df_norm[c] = 0

radar_data = df_norm.groupby("class")[radar_feats].mean().reset_index()

fig_radar = go.Figure()
for l, c in [("Human", "#1f77b4"), ("AI", "#ff7f0e")]:
    if l in radar_data["class"].values:
        v = radar_data.loc[radar_data["class"]==l, radar_feats].values.flatten().tolist()
        fig_radar.add_trace(go.Scatterpolar(
            r=v+v[:1], 
            theta=[METRIC_LABELS.get(x, x) for x in radar_feats] + [METRIC_LABELS.get(radar_feats[0], radar_feats[0])], 
            fill='toself', 
            name=l, 
            line_color=c
        ))

fig_radar.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 1])), 
    height=500, 
    margin=dict(t=40, b=40),
    title="Average linguistic profile (Normalized)"
)
st.plotly_chart(fig_radar, use_container_width=True)

# --- SECTION 6: 2D PROJECTION (PCA) ---
st.divider()
st.subheader("6. Global separability map (PCA)")
st.markdown("Dimensionality reduction of all metrics into 2 dimensions to visualize clusters.")

features_pca = ["reading_ease", "lexical_diversity", "sent_len_std", "adj_ratio", "word_count"]
x_pca = StandardScaler().fit_transform(df[features_pca].dropna())
pca_data = PCA(n_components=2).fit_transform(x_pca)
df_pca = pd.DataFrame(data=pca_data, columns=['PC1', 'PC2'])
df_pca['Class'] = df['class']

fig_pca = px.scatter(
    df_pca, 
    x="PC1", 
    y="PC2", 
    color="Class", 
    opacity=0.5, 
    color_discrete_map={"Human": "#1f77b4", "AI": "#ff7f0e"},
    title="Principal component analysis (PCA)"
)
st.plotly_chart(fig_pca, use_container_width=True)

# --- SECTION 7: TEXT INSPECTOR ---
st.divider()
st.subheader("7. Anomaly inspector")

sort_col = st.selectbox("Sort by metric:", features_pca, index=2)
col1, col2 = st.columns(2)

# Fix for duplicate columns when selecting display columns
cols_base = ["class", sort_col, "word_count"]
if "text_snippet" in df.columns:
    cols_base.append("text_snippet")
elif "article" in df.columns:
    cols_base.append("article")

cols_show = list(dict.fromkeys(cols_base)) # Remove duplicates while preserving order

with col1:
    st.markdown("⬇️ **Lowest values**")
    st.dataframe(df.sort_values(sort_col).head(5)[cols_show], hide_index=True)
with col2:
    st.markdown("⬆️ **Highest values**")
    st.dataframe(df.sort_values(sort_col, ascending=False).head(5)[cols_show], hide_index=True)