import joblib
import pandas as pd
import streamlit as st

from src import config
from src.feature_extraction import FEATURE_NAMES, extract_features
from src.predict import top_terms

st.set_page_config(page_title="AI Text Detector", page_icon="🔎", layout="wide")
st.title("AI Text Detector")
st.caption("A lightweight text analysis project. Predictions are estimates, not proof of authorship.")

@st.cache_resource
def load_models():
    models = {}
    for key, path in [("Proposed", config.PROPOSED_MODEL_PATH), ("Baseline", config.BASELINE_MODEL_PATH)]:
        if path.exists():
            models[key] = joblib.load(path)
    return models

models = load_models()
if not models:
    st.warning("No trained models found. Run `python main.py prepare` and `python main.py train` first.")

text_input = st.text_area("Paste text to analyse", height=220, placeholder="Paste at least five words...")
chosen = st.selectbox("Model", list(models.keys()), index=0 if "Proposed" in models else 0) if models else ""
if st.button("Analyse text", type="primary"):
    if len(text_input.split()) < config.MIN_WORDS_PREDICT:
        st.warning(f"Please enter at least {config.MIN_WORDS_PREDICT} words.")
    else:
        model = models[chosen]
        p_ai = float(model.predict_proba([text_input])[0][1]) if hasattr(model, "predict_proba") else None
        prediction = model.predict([text_input])[0]
        if p_ai is not None:
            confidence = max(p_ai, 1-p_ai)
            st.metric("Prediction", "AI-like" if prediction == 1 else "Human-like", f"Estimated confidence: {confidence:.1%}")
            st.progress(p_ai, text=f"Model estimate: AI-like {p_ai:.1%} / Human-like {(1-p_ai):.1%}")
        else:
            st.metric("Prediction", "AI-like" if prediction == 1 else "Human-like")
            st.caption("This model's decision score is not a calibrated probability.")
        if len(text_input.split()) < config.WARN_WORDS_PREDICT:
            st.warning("Short texts are particularly unreliable for this kind of detector.")
        st.subheader("Writing analysis")
        values = dict(zip(FEATURE_NAMES, extract_features(text_input)))
        display = {"Word count": values["word_count"], "Sentence count": values["sentence_count"],
                   "Average sentence length": values["avg_sentence_len"],
                   "Vocabulary diversity": values["vocab_richness"],
                   "Punctuation ratio": values["punctuation_ratio"], "Comma ratio": values["comma_ratio"],
                   "Question ratio": values["question_ratio"], "Exclamation ratio": values["exclamation_ratio"],
                   "Repeated word ratio": values["repeated_word_ratio"], "Repeated bigram ratio": values["repeated_bigram_ratio"]}
        st.dataframe(pd.DataFrame(display.items(), columns=["Feature", "Value"]), hide_index=True, use_container_width=True)
        ai_terms, human_terms = top_terms(model, text_input)
        if ai_terms or human_terms:
            st.subheader("Model-supported term explanation")
            left, right = st.columns(2)
            left.write("**Terms pushing toward AI-like**")
            left.write(", ".join(ai_terms) or "Not available for this model")
            right.write("**Terms pushing toward Human-like**")
            right.write(", ".join(human_terms) or "Not available for this model")
        st.caption("Term explanations are limited to supported linear TF-IDF models; they do not explain every decision.")

st.divider()
st.subheader("Experiment results")
for title, file in [("Model comparison", "all_results.csv"), ("TF-IDF representation", "tfidf_comparison.csv"), ("Feature ablation", "feature_ablation.csv")]:
    path = config.RESULTS_DIR / file
    with st.expander(title, expanded=title == "Model comparison"):
        if path.exists():
            table = pd.read_csv(path)
            st.dataframe(table, use_container_width=True)
            numeric = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc"] if c in table.columns]
            if numeric and "model" in table.columns:
                st.bar_chart(table.set_index("model")[numeric])
        else:
            st.info(f"No saved results yet. Run the evaluation command to generate `{file}`. Results are not prefilled.")

robust_path = config.RESULTS_DIR / "all_results.csv"
with st.expander("Robustness: original vs modified texts"):
    if robust_path.exists():
        robust = pd.read_csv(robust_path)
        subset = robust[robust["test_set"].isin(["original", "modified (all types)"])]
        if not subset.empty:
            st.dataframe(subset, use_container_width=True)
            if {"model", "training", "test_set", "f1"}.issubset(subset.columns):
                chart = subset.pivot_table(index=["model", "training"], columns="test_set", values="f1")
                st.bar_chart(chart)
    else:
        st.info("Run `python main.py evaluate` to generate robustness measurements.")

st.info("AI-text detection is probabilistic. Editing, paraphrasing, topic, writing style, language and dataset bias can affect results. Do not use this prediction alone to judge authorship or academic integrity.")
