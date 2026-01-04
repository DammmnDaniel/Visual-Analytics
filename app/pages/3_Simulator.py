import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import plotly.graph_objects as go
import re
import google.generativeai as genai
import pickle

# Safe Imports & NLP Setup
try:
    import spacy
    import textstat
    from textblob import TextBlob
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        nlp = None
except ImportError:
    nlp = None
    textstat = None
    TextBlob = None

# Constants and Configurations
METRIC_LABELS = {
    "word_count": "Total Words",
    "avg_sentence_length": "Avg Sentence Length",
    "sent_len_std": "Sentence Length Std Dev (Rhythm)",
    "lexical_diversity": "Lexical Diversity (TTR)",
    "stopword_ratio": "Stopword Ratio",
    "adj_ratio": "Adjective Ratio",
    "verb_ratio": "Verb Ratio",
    "noun_ratio": "Noun Ratio",
    "entity_ratio": "Named Entity Ratio",
    "sentiment_polarity": "Sentiment Polarity",
    "reading_ease": "Flesch Reading Ease"
}

SCENARIOS = {
    "Conservative (Regulation)": {"k": 0.35, "t0": 2030, "desc": "Slow adoption due to copyright laws."},
    "Realistic (Trend)": {"k": 0.55, "t0": 2027, "desc": "Current trend. AI dominates search by 2027."},
    "Disruptive (Singularity)": {"k": 0.90, "t0": 2025, "desc": "Immediate, uncontrolled mass adoption."},
}

# Extracted stopwords list (light version)
STOPWORDS_LITE = set([
    'the', 'is', 'at', 'which', 'on', 'and', 'a', 'an', 'of', 'to', 'in', 'that', 'it', 'for', 'with', 'as', 'by',
    'this', 'are', 'was', 'were', 'be', 'been', 'has', 'have', 'had', 'but', 'or', 'not', 'from', 'they', 'we',
    'he', 'she', 'his', 'her', 'its', 'their', 'our', 'you', 'your', 'me', 'my', 'so', 'if', 'out', 'up', 'about',
    'who', 'what', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'nor', 'too', 'very', 'can', 'will', 'just', 'should', 'now'
])

# Helper functions

def get_feature_means_by_label(): 
    """
    Returns the baseline profiles based on your real EDA data.
    """
    human_profile = {
        "avg_sentence_length": 27.14, "sent_len_std": 12.48,
        "lexical_diversity": 0.46, "stopword_ratio": 0.37, 
        "adj_ratio": 0.06, "verb_ratio": 0.10, "noun_ratio": 0.18, 
        "entity_ratio": 0.10, "sentiment_polarity": 0.08, "reading_ease": 50.81
    }
    ai_profile = {
        "avg_sentence_length": 27.23, "sent_len_std": 9.48,
        "lexical_diversity": 0.55, "stopword_ratio": 0.33, 
        "adj_ratio": 0.08, "verb_ratio": 0.11, "noun_ratio": 0.20, 
        "entity_ratio": 0.09, "sentiment_polarity": 0.07, "reading_ease": 30.27
    }
    return human_profile, ai_profile

def analyze_text_full(text):
    """
    Extracts stylometric features using Notebook Logic or Robust Fallback.
    """
    if not text: return {}
    
    # Strategy A: Notebook Logic (Spacy)
    if nlp is not None and textstat is not None:
        try:
            doc = nlp(text)
            if len(doc) == 0: return {}
            
            sentence_lengths = [len(sent) for sent in doc.sents]
            num_sentences = len(sentence_lengths)
            sent_len_std = np.std(sentence_lengths) if num_sentences > 1 else 0
            
            pos_counts = doc.count_by(spacy.attrs.POS)
            num_tokens = len(doc)
            unique_words = len(set([token.text.lower() for token in doc if token.is_alpha]))
            
            return {
                "word_count": num_tokens,
                "avg_sentence_length": round(np.mean(sentence_lengths), 2) if sentence_lengths else 0,
                "sent_len_std": round(sent_len_std, 2),
                "lexical_diversity": round(unique_words / num_tokens, 3) if num_tokens else 0,
                "stopword_ratio": round(sum(1 for t in doc if t.is_stop) / num_tokens, 3),
                "adj_ratio": round(pos_counts.get(spacy.symbols.ADJ, 0) / num_tokens, 3),
                "verb_ratio": round(pos_counts.get(spacy.symbols.VERB, 0) / num_tokens, 3),
                "noun_ratio": round(pos_counts.get(spacy.symbols.NOUN, 0) / num_tokens, 3),
                "entity_ratio": round(len(doc.ents) / num_tokens, 3),
                "sentiment_polarity": round(TextBlob(text).sentiment.polarity, 2) if TextBlob else 0,
                "reading_ease": round(textstat.flesch_reading_ease(text), 1)
            }
        except Exception:
            pass 

    # Strategy B: Robust Fallback (Regex + TextBlob)
    try:
        clean_text = re.sub(r'\n+', ' ', text)
        sentences = [s.strip() for s in re.split(r'[.!?]+', clean_text) if len(s.strip()) > 0]
        words = re.findall(r'\w+', clean_text.lower())
        num_tokens = len(words)
        
        if num_tokens == 0: return {}
        
        sent_lens = [len(re.findall(r'\w+', s)) for s in sentences]
        
        adj_c, verb_c, noun_c = 0, 0, 0
        sentiment = 0
        if 'TextBlob' in globals() and TextBlob:
            try:
                blob = TextBlob(text)
                tags = blob.tags
                adj_c = sum(1 for w, t in tags if t.startswith('JJ'))
                verb_c = sum(1 for w, t in tags if t.startswith('VB'))
                noun_c = sum(1 for w, t in tags if t.startswith('NN'))
                sentiment = blob.sentiment.polarity
            except: pass
            
        def count_syllables(w):
            return max(1, len(re.findall(r'[aeiouy]+', w.lower())))
        num_syllables = sum(count_syllables(w) for w in words)
        num_sents = max(1, len(sentences))
        reading_ease = 206.835 - (1.015 * (num_tokens / num_sents)) - (84.6 * (num_syllables / num_tokens))

        return {
            "word_count": num_tokens,
            "avg_sentence_length": round(np.mean(sent_lens), 2),
            "sent_len_std": round(np.std(sent_lens), 2),
            "lexical_diversity": round(len(set(words)) / num_tokens, 3),
            "stopword_ratio": round(sum(1 for w in words if w in STOPWORDS_LITE) / num_tokens, 3),
            "adj_ratio": round(adj_c / num_tokens, 3),
            "verb_ratio": round(verb_c / num_tokens, 3),
            "noun_ratio": round(noun_c / num_tokens, 3),
            "entity_ratio": 0.05, 
            "sentiment_polarity": round(sentiment, 2),
            "reading_ease": round(reading_ease, 1) 
        }
    except Exception:
        return {}

def predict_origin(metrics):
    """
    Simulates a prediction if the real XGBoost model is missing.
    Logic: Uses 'sent_len_std' (Rhythm) as a strong proxy.
    """
    score_std = 0
    if metrics.get('sent_len_std', 0) > 11: score_std = -0.4 # More Human
    else: score_std = 0.4 # More AI
    
    score_re = 0
    if metrics.get('reading_ease', 50) < 40: score_re = 0.3 # More AI
    else: score_re = -0.2
    
    prob_ai = 0.5 + score_std + score_re
    prob_ai = max(0.01, min(0.99, prob_ai))
    return prob_ai


def build_advanced_prompt(user_text, current_metrics, future_metrics, target_year, scenario_name):
    """
    Construye un prompt basado en RATIOS MATEMÁTICOS.
    Calcula cuántas veces debe multiplicar/dividir la longitud.
    """
    instructions = []
    
    curr_len = max(1, current_metrics.get('avg_sentence_length', 20))
    targ_len = future_metrics.get('avg_sentence_length', 20)
    ratio_len = targ_len / curr_len
    
    if ratio_len > 1.6:
        instructions.append(f"🔵 AGGRESSIVE MERGING (Target x{ratio_len:.1f} length): Combine every 2 or 3 sentences into one complex structure. Use semicolons and relative clauses (which, that, who).")
    elif ratio_len > 1.2:
        instructions.append("🔵 MODERATE MERGING: Connect short related sentences using 'and', 'but', or 'because'. Avoid chopping flow.")
    elif ratio_len < 0.6:
        instructions.append(f"🔴 AGGRESSIVE CHOPPING (Target x{ratio_len:.1f} length): Break every sentence into 2 parts. Eliminate all conjunctions. Be telegraphic.")
    elif ratio_len < 0.8:
        instructions.append("🔴 MODERATE CHOPPING: Split compound sentences. Use simple Subject-Verb-Object structure.")
    
    curr_lex = current_metrics.get('lexical_diversity', 0.5)
    targ_lex = future_metrics.get('lexical_diversity', 0.5)
    diff_lex = targ_lex - curr_lex
    
    if diff_lex < -0.1:
        instructions.append("📉 DUMBING DOWN: Use only the most common 1000 words in English. Repeat nouns instead of using pronouns. Be repetitive.")
    
    targ_stop = future_metrics.get('stopword_ratio', 0.4)
    if targ_stop > 0.42: 
        instructions.append("☁️ HIGH DENSITY/FLUFF: Use excessive function words (the, of, in, to). Use passive voice constructions to inflate word count without adding meaning.")

    style_guide = "\n".join(instructions)
    if not style_guide:
        style_guide = "Maintain current structure but adopt a more neutral, AI-generated tone."

    prompt = f"""
    ROLE: You are a Linguistic Transformation Engine.
    TASK: Rewrite the input text to strictly satisfy the mathematical targets below.
    
    CONTEXT: The user wants to simulate text from the year {target_year} ({scenario_name}).
    
    ---
    🛠️ **MECHANICAL INSTRUCTIONS:**
    {style_guide}
    ---
    
    **MATHEMATICAL TARGETS:**
    1.  Sentence length: Change from {curr_len:.1f} to **{targ_len:.1f}** words/sentence. (Ratio: {ratio_len:.2f}x)
    2.  Vocabulary complexity: Target {targ_lex:.2f} TTR.
    
    **INPUT TEXT:**
    "{user_text}"
    
    **OUTPUT:** Return ONLY the rewritten text. Do not output the metrics.
    """
    
    return prompt

# Configuration of the Streamlit page
st.set_page_config(page_icon="🔮", layout="wide")
st.title("Linguistic Evolution Simulator")
st.markdown("**Visual Analytics Final project** | Human vs. Synthetic Text Analysis")

# Data Loading
means_h, means_ai = get_feature_means_by_label()

# Sidebar Configuration
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("💎 Google Gemini API Key", type="password")
st.sidebar.info("This project simulates evolution of language due to high exposure to AI-generated text.")

# ==============================================================================
# TABS
# ==============================================================================
tab_macro, tab_micro = st.tabs(["🌍 Macro simulation (Bass model)", "🔬 Micro lab (Rewriter)"])

# ==============================================================================
# TAB 1: MACRO ANALYSIS
# ==============================================================================
with tab_macro:
    metrics_for_sim = ["stopword_ratio", "reading_ease", "sent_len_std", "lexical_diversity"]
    metrics_for_sim = [m for m in metrics_for_sim if m in means_h]
    with st.expander("📘 Advanced Theory: Bass diffusion model dynamics"):
            st.markdown(r"""
            ### Why apply this model to language?
            Originally developed for marketing analysis, the **Bass diffusion model** is ideal for simulating linguistic shifts because language evolves like a "viral technology": it spreads through **Innovation** (new usage adoption) and **Imitation** (social pressure).

            ### The Differential Equation
            The rate of adoption of artificial syntax is defined by the following differential equation:
            
            $$
            \frac{f(t)}{1 - F(t)} = p + q F(t)
            $$

            Where:
            * **$F(t)$**: The fraction of the total population (texts) that has adopted AI patterns at time $t$.
            * **$p$ (Coefficient of innovation):** Represents **External influence**. In our context, this is the direct adoption of tools (e.g., using an LLM to draft an email). It is constant and independent of prior adopters.
            * **$q$ (Coefficient of imitation):** Represents **Internal/Social contagion**. This is the critical factor for homogenization: humans unconsciously adopt AI-like syntax because *the corpus they read* is increasingly saturated with it. The pressure increases as $F(t)$ grows.
            
            ### S-Curve Interpretation
            The interaction between $p$ and $q$ generates a Sigmoid (S-shaped) curve:
            1.  **Slow start:** Only innovators ($p$) adopt the style.
            2.  **Exponential explosion:** Social contagion ($q$) overtakes innovation. Adoption accelerates rapidly.
            3.  **Saturation:** The linguistic market reaches its potential ($m$), and the rate of change decays.
            """)
            
    #st.divider()
        
    st.header("1. Static mixing lab (What-If)")
    st.markdown("Manually experiment: What does the linguistic 'fingerprint' look like if we mix Human and AI writing in specific proportions?")

    col_control, col_radar = st.columns([1, 2])

    with col_control:
        pct_ia = st.slider("AI Penetration level (%)", 0, 100, 40, 5)
        p_mix = pct_ia / 100.0
        st.info(f"Scenario: **{100-pct_ia}% Human** + **{pct_ia}% Synthetic**")

    with col_radar:
        def normalize_for_radar(val, metric_name):
            if metric_name == "reading_ease": return val / 100.0
            if metric_name == "sent_len_std": return val / 20.0
            return val

        radar_cols = ["lexical_diversity", "sent_len_std", "reading_ease", "adj_ratio", "stopword_ratio"]
        radar_cols = [c for c in radar_cols if c in means_h]

        mixed_values = []
        for m in radar_cols:
            val_h = normalize_for_radar(means_h.get(m, 0), m)
            val_ai = normalize_for_radar(means_ai.get(m, 0), m)
            mixed_values.append((1 - p_mix) * val_h + p_mix * val_ai)

        fig_radar = go.Figure()
        
        fig_radar.add_trace(go.Scatterpolar(
            r=[normalize_for_radar(means_h.get(m, 0), m) for m in radar_cols],
            theta=[METRIC_LABELS.get(m, m) for m in radar_cols],
            fill='toself', name='Pure human (Ref)', line_color='#1f77b4', opacity=0.3
        ))

        fig_radar.add_trace(go.Scatterpolar(
            r=mixed_values,
            theta=[METRIC_LABELS.get(m, m) for m in radar_cols],
            fill='toself', name=f'Mix ({pct_ia}% AI)', line_color='#ff7f0e'
        ))

        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), height=400, title="Stylistic Footprint Contraction")
        st.plotly_chart(fig_radar, use_container_width=True)


    st.divider()
    st.header("2. Temporal projection (2025–2035)")
    
    col_scen, col_params = st.columns([2, 1])
    with col_scen:
        scenario_name_macro = st.selectbox("Select future scenario:", list(SCENARIOS.keys()), index=1)
        params = SCENARIOS[scenario_name_macro]
        st.caption(f"📝 *{params['desc']}*")
    with col_params:
        st.markdown("**Model parameters:**")
        c1, c2 = st.columns(2)
        c1.metric("Velocity (k)", params['k'])
        c2.metric("Inflection (t0)", params['t0'])

    years = np.arange(2024, 2036)
    L = 0.95
    k = params["k"]
    t0 = params["t0"]
    adoption = L / (1 + np.exp(-k * (years - t0)))

    df_adoption = pd.DataFrame({"year": years, "adoption_ia": adoption})
    chart_adoption = alt.Chart(df_adoption).mark_line(point=True, color="#ff7f0e", strokeWidth=3).encode(
        x=alt.X("year:O", title="Year"),
        y=alt.Y("adoption_ia:Q", title="AI Market share (0-1)", scale=alt.Scale(domain=[0, 1])),
        tooltip=["year", alt.Tooltip("adoption_ia", format=".1%")]
    ).properties(height=200, title="Tech adoption curve (S-Model)")
    st.altair_chart(chart_adoption, use_container_width=True)

    st.subheader("Impact on linguistic quality")
    metric_to_sim = st.selectbox("Metric to project:", metrics_for_sim, index=0, format_func=lambda x: METRIC_LABELS.get(x, x))

    mh = means_h[metric_to_sim]
    ma = means_ai[metric_to_sim]
    metric_values = (1 - adoption) * mh + adoption * ma

    df_metric = pd.DataFrame({"year": years, "metric_value": metric_values, "adoption_ia": adoption})

    chart_metric = alt.Chart(df_metric).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("year:O", title="Year"),
        y=alt.Y("metric_value:Q", title=f"Avg value: {METRIC_LABELS.get(metric_to_sim, metric_to_sim)}", scale=alt.Scale(zero=False)),
        tooltip=["year", alt.Tooltip("metric_value", format=".2f")]
    ).properties(height=300, title=f"Projected degradation: {METRIC_LABELS.get(metric_to_sim, metric_to_sim)}")

    rule_h = alt.Chart(pd.DataFrame({'y': [mh]})).mark_rule(color='#1f77b4', strokeDash=[5,5]).encode(y='y')
    rule_ai = alt.Chart(pd.DataFrame({'y': [ma]})).mark_rule(color='#ff7f0e', strokeDash=[5,5]).encode(y='y')
    st.altair_chart(chart_metric + rule_h + rule_ai, use_container_width=True)

# ==============================================================================
# TAB 2: MICRO SIMULATION
# ==============================================================================
with tab_micro:
    st.subheader("🔬 The Linguistic time machine")
    st.markdown("This simulation rewrites text based on the **Mathematical models** defined in the Macro section.")

    st.markdown("### 1. Simulation configuration")
    c_conf1, c_conf2 = st.columns(2)
    with c_conf1:
        target_year = st.slider("📅 Target year", 2024, 2035, 2030, key="sim_year")
    with c_conf2:
        scenario_flavor = st.selectbox("📉 Bass adoption scenario", list(SCENARIOS.keys()), index=1)
        
    params_micro = SCENARIOS[scenario_flavor]
    k_sim = params_micro["k"]
    t0_sim = params_micro["t0"]
    L_sim = 0.95
    adoption_factor = L_sim / (1 + np.exp(-k_sim * (target_year - t0_sim)))
    
    st.info(f"**Simulation Logic:** Using **{scenario_flavor}** ($k={k_sim}, t_0={t0_sim}$). In **{target_year}**, AI Influence is **{adoption_factor*100:.1f}%**.")
    st.divider()

    st.markdown("### 2. Input text")
    user_text = st.text_area("Paste the text you want to evolve:", height=150, placeholder="Paste a paragraph (at least 3 sentences)...")

    if user_text and len(user_text.split()) > 10:
        current_metrics = analyze_text_full(user_text)
        
        # AI Prediction Check
        st.markdown("#### AI Probability check")
        prob = predict_origin(current_metrics)
        color_pred = "red" if prob > 0.5 else "green"
        label_pred = "⚠️ Likely AI-generated" if prob > 0.5 else "✅ Likely Human-written"
        st.markdown(f"**Current status:** <span style='color:{color_pred}; font-weight:bold'>{label_pred} ({prob*100:.1f}%)</span>", unsafe_allow_html=True)
        st.progress(prob)
        # ---------------------------------------
        
        future_metrics = {}
        for metric, val_ai in means_ai.items():
            val_h = means_h.get(metric, val_ai)
            projected_val = (1 - adoption_factor) * val_h + adoption_factor * val_ai
            future_metrics[metric] = round(projected_val, 2)

        st.divider()
        st.subheader("3. Simulation & results")

        if api_key:
            if st.button(f"🚀 Run simulation ({target_year})", type="primary", use_container_width=True):
                with st.spinner(f"Evolving text based on {scenario_flavor} curve..."):
                    try:
                        genai.configure(api_key=api_key)
                        
                        generation_config = genai.types.GenerationConfig(
                            # Temperature 0.0 o 0.1: more focused outputs
                            temperature=0.1, 
                            
                            # Top_p looser (0.6-0.9)
                            top_p=0.6, 
                            
                            # Top_k (20-30)
                            top_k=20,
                            
                            # Max Output Tokens
                            max_output_tokens=2060, 
)
                        model = genai.GenerativeModel('gemini-2.5-flash-lite-preview-09-2025', generation_config=generation_config)
                        
                        # We use the advanced prompt with structural constraints
                        prompt = build_advanced_prompt(
                            user_text, 
                            current_metrics, 
                            future_metrics, 
                            target_year, 
                            scenario_flavor
                        )
                        
                        response = model.generate_content(prompt)
                        rewritten_text = response.text.strip()
                        
                        col_res1, col_res2 = st.columns(2)
                        with col_res1:
                            st.markdown("**Original text:**")
                            st.info(user_text)
                        with col_res2:
                            st.markdown(f"**Simulated text ({target_year}):**")
                            st.success(rewritten_text)
                            
                        # Re-run Prediction on New Text
                        new_metrics = analyze_text_full(rewritten_text)
                        new_prob = predict_origin(new_metrics)
                        new_label = "⚠️ Likely AI" if new_prob > 0.5 else "✅ Likely Human"
                        st.caption(f"New AI probability: {new_label} ({new_prob*100:.1f}%)")
                        
                        st.markdown("#### 📊 Stylometric validation")
                        comparison_data = []
                        for k in future_metrics.keys():
                            if k == "word_count": continue
                            row = {
                                "Metric": METRIC_LABELS.get(k, k),
                                "Original": current_metrics.get(k, 0),
                                "Target": future_metrics.get(k, 0),
                                "Simulated": new_metrics.get(k, 0)
                            }
                            row["Deviation"] = round(abs(row["Simulated"] - row["Target"]), 2)
                            comparison_data.append(row)
                            
                        df_comp = pd.DataFrame(comparison_data)
                        st.dataframe(df_comp.style.background_gradient(subset=["Deviation"], cmap="Reds"), use_container_width=True)

                    except Exception as e:
                        st.error(f"API Error: {e}")
        else:
            st.warning("⚠️ Please enter a Google Gemini API Key in the sidebar.")
            st.markdown("#### Target metrics preview")
            preview_df = pd.DataFrame({
                "Metric": [METRIC_LABELS.get(k,k) for k in future_metrics.keys() if k!="word_count"],
                "Current value": [current_metrics.get(k,0) for k in future_metrics.keys() if k!="word_count"],
                f"Target {target_year}": [future_metrics[k] for k in future_metrics.keys() if k!="word_count"]
            })
            st.dataframe(preview_df, use_container_width=True)
    else:
        st.info("Waiting for input text...")