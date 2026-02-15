"""
Streamlit App — Resume-Job Match Predictor
==========================================
Upload a resume PDF (or paste text) and a job description to get:
    • Match score percentage
    • Fit category (Strong / Moderate / Weak)
    • Missing skills ranked by importance
    • Model confidence breakdown

Run with:
    streamlit run src/app.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure src/ is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import preprocess_text
from feature_engineering import build_combined_text, load_vectorizer
from model_training import load_model
from skill_gap import detect_skill_gaps

# Try to import PyPDF2 for PDF parsing
try:
    from PyPDF2 import PdfReader
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'trained_model.pkl')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'vectorizer.pkl')


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def extract_text_from_pdf(uploaded_file) -> str:
    """Extract text from an uploaded PDF file."""
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def get_match_category(score: float) -> tuple:
    """
    Convert match score to category.

    Returns (category_name, color_emoji)
    """
    if score >= 80:
        return "🟢 Strong Match", "success"
    elif score >= 50:
        return "🟡 Moderate Match", "warning"
    else:
        return "🔴 Weak Match", "error"


def predict_match(resume_text: str, job_text: str, model, vectorizer) -> dict:
    """
    Run the full prediction pipeline on a single resume-job pair.

    Returns dict with score, category, probabilities, and skill gaps.
    """
    # Preprocess
    resume_clean = preprocess_text(resume_text)
    job_clean = preprocess_text(job_text)

    # Build combined text and vectorize
    combined = build_combined_text(pd.Series([resume_clean]), pd.Series([job_clean]))
    X = vectorizer.transform(combined)

    # Predict
    prediction = model.predict(X)[0]

    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X)[0]
    else:
        probabilities = np.zeros(3)
        probabilities[prediction] = 1.0

    # Convert to match score (weighted probability)
    # Weak=0, Moderate=50, Strong=100 → weighted average
    match_score = (probabilities[0] * 15 + probabilities[1] * 60 + probabilities[2] * 95)
    match_score = round(min(max(match_score, 0), 100), 1)

    # Skill gap analysis
    skill_result = detect_skill_gaps(resume_text, job_text)

    category, color = get_match_category(match_score)

    return {
        'match_score': match_score,
        'category': category,
        'color': color,
        'prediction': prediction,
        'probabilities': probabilities,
        'skill_gaps': skill_result,
    }


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main():
    # Page config
    st.set_page_config(
        page_title="Resume-Job Match Predictor",
        page_icon="📄",
        layout="wide",
    )

    # Custom styling
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .score-big {
        font-size: 3rem;
        font-weight: bold;
    }
    .skill-tag {
        display: inline-block;
        padding: 4px 12px;
        margin: 3px;
        border-radius: 16px;
        font-size: 0.85rem;
    }
    .skill-match {
        background-color: #d4edda;
        color: #155724;
    }
    .skill-missing {
        background-color: #f8d7da;
        color: #721c24;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown("<h1 class='main-header'>📄 Resume–Job Match Predictor</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center; color:gray;'>"
        "Upload your resume and paste a job description to see how well you match!"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    # Check if model files exist
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        st.error(
            "⚠️ Model files not found! Please run the training pipeline first:\n\n"
            "```bash\n"
            "python src/data_preparation.py\n"
            "python src/model_training.py\n"
            "```"
        )
        return

    # Load model and vectorizer (cached)
    @st.cache_resource
    def load_assets():
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer

    model, vectorizer = load_assets()

    # --- Input columns ---
    col_resume, col_job = st.columns(2)

    with col_resume:
        st.subheader("📝 Resume")
        input_method = st.radio(
            "Input method:",
            ["Paste Text", "Upload PDF"],
            horizontal=True,
            key="input_method"
        )

        resume_text = ""
        if input_method == "Upload PDF":
            if PDF_SUPPORT:
                uploaded = st.file_uploader("Upload Resume PDF", type=["pdf"])
                if uploaded:
                    resume_text = extract_text_from_pdf(uploaded)
                    with st.expander("📋 Extracted Text Preview"):
                        st.text(resume_text[:2000] + ("..." if len(resume_text) > 2000 else ""))
            else:
                st.warning("PyPDF2 not installed. Please use 'Paste Text' instead or install PyPDF2.")
        else:
            resume_text = st.text_area(
                "Paste your resume text here:",
                height=300,
                placeholder="Paste your full resume text here...",
            )

    with col_job:
        st.subheader("💼 Job Description")
        job_text = st.text_area(
            "Paste the job description here:",
            height=330,
            placeholder="Paste the full job description here...",
        )

    st.divider()

    # --- Analyze button ---
    analyze = st.button("🔍 Analyze Match", type="primary", use_container_width=True)

    if analyze:
        if not resume_text.strip():
            st.error("Please provide a resume (paste text or upload PDF).")
            return
        if not job_text.strip():
            st.error("Please provide a job description.")
            return

        with st.spinner("Analyzing match..."):
            result = predict_match(resume_text, job_text, model, vectorizer)

        # --- Results ---
        st.divider()
        st.subheader("📊 Results")

        # Score & Category
        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='score-big'>{result['match_score']}%</div>"
                f"<div>Match Score</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        with res_col2:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div style='font-size:2rem;'>{result['category']}</div>"
                f"<div>Fit Category</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        with res_col3:
            top_prob = max(result['probabilities']) * 100
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='score-big'>{top_prob:.0f}%</div>"
                f"<div>Model Confidence</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        # Probability breakdown
        st.markdown("#### 📈 Model Confidence Breakdown")
        prob_df = pd.DataFrame({
            'Category': ['Weak Match', 'Moderate Match', 'Strong Match'],
            'Probability': result['probabilities'],
        })
        st.bar_chart(prob_df.set_index('Category'), height=200)

        # --- Skill Analysis ---
        st.divider()
        st.subheader("🎯 Skill Gap Analysis")

        gaps = result['skill_gaps']
        skill_col1, skill_col2 = st.columns(2)

        with skill_col1:
            st.markdown(f"**✅ Matching Skills ({len(gaps['matching_skills'])})**")
            if gaps['matching_skills']:
                tags = " ".join(
                    f"<span class='skill-tag skill-match'>{s}</span>"
                    for s in gaps['matching_skills']
                )
                st.markdown(tags, unsafe_allow_html=True)
            else:
                st.info("No matching skills detected.")

        with skill_col2:
            st.markdown(f"**❌ Missing Skills ({len(gaps['missing_skills'])})**")
            if gaps['missing_skills']:
                tags = " ".join(
                    f"<span class='skill-tag skill-missing'>{s}</span>"
                    for s in gaps['missing_skills']
                )
                st.markdown(tags, unsafe_allow_html=True)
            else:
                st.success("No missing skills! Great match!")

        # Ranked missing skills
        if gaps['missing_ranked']:
            st.markdown("#### 📋 Missing Skills (Ranked by Importance)")
            for i, (skill, score) in enumerate(gaps['missing_ranked'][:15], 1):
                bar_width = int(score * 300)
                st.markdown(
                    f"**{i}.** `{skill}` — importance: {score:.3f} "
                    f"<span style='display:inline-block; width:{bar_width}px; height:12px; "
                    f"background:linear-gradient(90deg, #e74c3c, #f39c12); border-radius:6px;'>"
                    f"</span>",
                    unsafe_allow_html=True
                )

    # Footer
    st.divider()
    st.markdown(
        "<p style='text-align:center; color:gray; font-size:0.8rem;'>"
        "⚠️ This is a beginner ML project using synthetic labels. "
        "Not production-ready. Results are approximate."
        "</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
