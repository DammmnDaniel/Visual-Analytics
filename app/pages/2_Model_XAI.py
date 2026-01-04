import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
import plotly.express as px  

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from src.model_utils import load_dataset, load_model, get_train_test_split

# Page Configuration
st.set_page_config(page_icon="🧠", layout="wide")

st.title("Model Explainability (XAI)")
st.markdown("We open the 'black box' of the XGBoost algorithm to understand not only what it predicts, but how and why.")

# Load Data and Model with Caching
@st.cache_data
def cached_dataset():
    return load_dataset()

@st.cache_resource
def cached_model():
    return load_model()

df = cached_dataset()
model = cached_model()

# Data Split
X_train, X_test, y_train, y_test = get_train_test_split(df)

# ==========================================
# 1. PERFORMANCE DIAGNOSIS (IMPROVED LAYOUT)
# ==========================================
st.markdown("### 1. Performance diagnosis")

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# METRICS (Displayed large at the top)
kpi1, kpi2, kpi3 = st.columns(3)
with kpi1:
    st.metric("Accuracy", f"{acc*100:.1f}%", delta="Global")
with kpi2:
    st.metric("F1-Score (AI Class)", f"{f1:.3f}", delta="AI Quality")
with kpi3:
    st.metric("Total tested", len(y_test), delta="Samples")

# [CONFUSION MATRIX SECTION REMOVED HERE]

# ==========================================
# SHAP CALCULATION (GLOBAL)
# ==========================================
st.divider()
st.markdown("### 2. Global importance (SHAP Beeswarm)")
st.markdown("Ranking of the variables that most influence the model's decision-making.")

sample_size = st.slider("Sample size for SHAP", 300, min(2000, len(X_test)), 800, 100)
X_sample = X_test.sample(sample_size, random_state=42)

# Recalculate predictions and real labels for this specific sample
y_pred_sample = model.predict(X_sample)
y_test_sample = y_test.loc[X_sample.index] 

# Optimized SHAP function
def compute_shap(_model, _X):
    explainer = shap.TreeExplainer(_model)
    shap_values = explainer(_X)
    return explainer, shap_values

explainer, shap_values = compute_shap(model, X_sample)

# Beeswarm Plot
fig_shap, ax = plt.subplots(figsize=(10, 6))
shap.plots.beeswarm(shap_values, max_display=12, show=False)
st.pyplot(fig_shap)

# ==========================================
# 3. BEHAVIORAL ANALYSIS (CORRECTED WITH PLOTLY)
# ==========================================
st.divider()
st.markdown("### 3. Behavioral analysis (Dependence plots)")
st.markdown("How does the model react to changes in a specific variable? Is it a linear relationship or are there thresholds?")

# Automatically calculate top features
feature_importance = np.abs(shap_values.values).mean(0)
top_idx = np.argsort(feature_importance)[::-1]
top_features_names = X_sample.columns[top_idx]

col_dep1, col_dep2 = st.columns([1, 3])

with col_dep1:
    feat_to_plot = st.selectbox("Select variable to analyze:", top_features_names[:6])
    st.info("""
    💡 **How to read this:**
    * **X Axis:** Actual value of the variable (e.g., Sentence length).
    * **Y Axis:** Impact on prediction (SHAP).
    * **Above 0:** Pushes towards AI.
    * **Below 0:** Pushes towards Human.
    """)

with col_dep2:
    # --- FIX: USING PLOTLY INSTEAD OF SHAP MATPLOTLIB ---
    # Extract raw data to plot ourselves
    feat_idx = list(X_sample.columns).index(feat_to_plot)
    
    # Create temp DF for the chart
    df_dep = pd.DataFrame({
        'Actual value': X_sample[feat_to_plot],
        'SHAP impact': shap_values.values[:, feat_idx],
        'Color': ["AI" if v > 0 else "Human" for v in shap_values.values[:, feat_idx]]
    })
    
    # Interactive Scatter plot
    fig_dep = px.scatter(
        df_dep, 
        x='Actual value', 
        y='SHAP impact',
        color='SHAP impact',
        color_continuous_scale="RdBu_r", # Red for AI, Blue for Human
        opacity=0.7,
        trendline="lowess", # Add smooth trendline to see the pattern
        trendline_color_override="black",
        title=f"Relationship: {feat_to_plot} vs Model decision"
    )
    
    # Horizontal line at 0 (Neutrality)
    fig_dep.add_hline(y=0, line_dash="dash", line_color="gray")
    
    st.plotly_chart(fig_dep, use_container_width=True)


# ==========================================
# 4. PREDICTION MICROSCOPE
# ==========================================
st.divider()
st.markdown("### 4. Prediction microscope")

mode = st.radio("What do you want to analyze?", ["Explore random predictions", "Analyze model errors"], horizontal=True)

if mode == "Explore random predictions":
    idx_local = st.slider("Select sample index:", 0, len(X_sample) - 1, 0)
    indices_to_show = [idx_local]
    st.caption("Exploring general cases from the test set.")

else: # ERROR ANALYSIS MODE
    error_mask = y_test_sample.values != y_pred_sample
    error_indices = np.where(error_mask)[0]
    
    if len(error_indices) > 0:
        sel_error = st.selectbox(
            "Select an error to investigate:", 
            error_indices, 
            format_func=lambda x: f"Index {x} (Real: {'AI' if y_test_sample.iloc[x]==1 else 'Human'} -> Pred: {'AI' if y_pred_sample[x]==1 else 'Human'})"
        )
        indices_to_show = [sel_error]
        st.warning(f"⚠️ You are viewing a case where the model FAILED. The chart shows which variables confused it.")
    else:
        st.success("Incredible! In this random sample, the model made no errors.")
        indices_to_show = [0]

# Render Waterfall
if indices_to_show:
    idx = indices_to_show[0]
    
    real_label = "AI" if y_test_sample.iloc[idx] == 1 else "Human"
    pred_label = "AI" if y_pred_sample[idx] == 1 else "Human"
    prob_ia = model.predict_proba(X_sample.iloc[[idx]])[0][1]
    
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
    col_kpi1.metric("Real label", real_label)
    col_kpi2.metric("Model prediction", pred_label, delta=None if real_label==pred_label else "FAIL", delta_color="inverse")
    col_kpi3.metric("Confidence (AI Prob)", f"{prob_ia:.2%}")

    fig_water, ax_water = plt.subplots(figsize=(8, 6))
    shap.plots.waterfall(shap_values[idx], max_display=10, show=False)
    st.pyplot(fig_water)


# ==========================================
# 5. DECISION PATTERNS (THE RIVER)
# ==========================================
st.divider()
st.markdown("### 5. Collective decision patterns (Decision plot)")

target_class = st.radio("View decision flow for:", ["AI class (Converges right)", "Human class (Converges left)"], horizontal=True)
target_val = 1 if "AI" in target_class else 0

indices_target = [i for i, v in enumerate(y_pred_sample) if v == target_val]

if len(indices_target) > 0:
    indices_plot = indices_target[:30]
    st.markdown(f"Visualizing decision trajectories for **{len(indices_plot)} texts** classified as **{'AI' if target_val==1 else 'Human'}**.")
    
    fig_dec, ax_dec = plt.subplots(figsize=(10, 8))
    shap.decision_plot(
        explainer.expected_value, 
        shap_values.values[indices_plot], 
        X_sample.iloc[indices_plot], 
        show=False
    )
    st.pyplot(fig_dec)
else:
    st.warning("Not enough samples of that class in the current selection.")