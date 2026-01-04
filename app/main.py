import sys
from pathlib import Path
from PIL import Image  # por si luego queréis meter un logo
import streamlit as st
import pandas as pd

# --- PATH SETUP ---
root_path = Path(__file__).parent.parent
sys.path.append(str(root_path))

# --- DATA LOADER ---
try:
    from src.model_utils import load_dataset
except ImportError:
    def load_dataset():
        # Dummy data por si falla el import
        data = {"text": ["a"] * 1000, "label": [0] * 500 + [1] * 500}
        return pd.DataFrame(data)

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="AI & Language – Visual Analytics",
    page_icon="🧬",
    layout="wide",
)

# --- LIGHT GLOBAL STYLE ---
st.markdown(
    """
    <style>
    h1, h2, h3, h4 {
        font-weight: 600;
    }
    .block-container {
        padding-top: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- SIDEBAR: NAVIGATION ---
st.sidebar.title("🧭 Roadmap")
st.sidebar.markdown(
    """
**1. EDA (Analysis)**  
Explore stylometric metrics and compare human vs AI-generated news.

**2. Model & XAI**  
See how the classifier behaves and which features drive its decisions.

**3. Simulator**  
Test AI adoption scenarios and see how the average style could evolve.
"""
)

st.sidebar.info("Use the sidebar pages to move through the project.")

# --- MAIN HEADER ---
st.title("Language under AI influence")
st.markdown(
    "#### Analysis and evolution of language under the influence of AI-generated content "
    "— a pilot study in journalism"
)

st.markdown("---")

# --- INTRO BLOCK: CONTEXT + GOAL ---
col1, col2 = st.columns([1.3, 1])

with col1:
    st.markdown("### Why this project?")
    st.write(
        """
Generative AI is starting to draft and rewrite news articles. That is convenient,
but it raises a basic question: **does AI leave a measurable linguistic fingerprint
on the text we read?**

In this project we take pre-2020 news as *human-written* articles and create
*AI-generated* versions by rewriting them with a large language model. On top of
that, we compute stylometric features, train a classifier, and build an interactive
dashboard to **inspect the data**, **explain the model** and **simulate future
language trends** as AI usage grows.
"""
    )

with col2:
    st.markdown("### What you can explore")
    st.markdown(
        """
- 🔍 **EDA:** distributions, correlations and PCA for human vs AI-generated news.  
- 🧠 **Model & XAI:** XGBoost performance + SHAP to see the “AI fingerprint”.  
- 🔮 **Simulator:** scenarios where AI-generated content increases and the average style shifts.
"""
    )

st.markdown("---")

# --- DATASET METRICS ---
st.markdown("### Training Data Overview")

try:
    df = load_dataset()
    n_total = len(df)
    n_human = int((df["label"] == 0).sum())
    n_ai = int((df["label"] == 1).sum())
    # Actual test accuracy que ya tenéis del notebook
    accuracy = "90.4%"
except Exception:
    n_total, n_human, n_ai = 0, 0, 0
    accuracy = "N/A"

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(label="Total articles", value=f"{n_total:,}")
with m2:
    st.metric(label="Human-written", value=f"{n_human:,}", delta="Human")
with m3:
    st.metric(label="AI-generated", value=f"{n_ai:,}", delta="AI-generated", delta_color="inverse")
with m4:
    st.metric(label="Model accuracy (test)", value=accuracy)

# Pequeño indicador visual del % de AI-generated en el corpus
if n_total > 0:
    frac_ai = n_ai / n_total
    st.caption(f"AI-generated share in the training corpus: **{frac_ai*100:.1f}%**")
    st.progress(frac_ai)
else:
    st.caption("AI-generated share in the training corpus: N/A")

st.caption(
    "The corpus combines a human baseline (news between 2015–2019) with "
    "AI-generated rewrites of the same articles, labeled as human vs AI-generated "
    "for training and evaluation."
)

st.markdown("---")

# --- CALL TO ACTION ---
c1, c2, c3 = st.columns([1, 2, 1])
with c2:
    st.success(
        "Start with **EDA (Analysis)** in the sidebar to compare human and AI-generated texts "
        "before moving on to the model and the simulator."
    )

# --- FOOTER ---
st.markdown(
    """
    <div style='text-align: center; color: #888; font-size: 12px; margin-top: 30px;'>
        Visual Analytics – Final Project (UPF) · 2025
    </div>
    """,
    unsafe_allow_html=True,
)
