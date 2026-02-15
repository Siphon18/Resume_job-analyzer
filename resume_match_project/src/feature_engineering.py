"""
Feature Engineering Module
==========================
Builds TF-IDF feature vectors from preprocessed resume and job description
text pairs. Provides functions to fit, transform, and save the vectorizer.
"""

import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'vectorizer.pkl')

# TF-IDF parameters (beginner-friendly choices)
MAX_FEATURES = 3000
NGRAM_RANGE = (1, 2)   # unigrams + bigrams


def build_combined_text(resume_clean: pd.Series, job_clean: pd.Series) -> pd.Series:
    """
    Combine resume and job description texts into a single string per pair.
    A separator token is added so the model can potentially learn boundary patterns.
    """
    return resume_clean + " __SEP__ " + job_clean


def fit_vectorizer(combined_texts: pd.Series) -> TfidfVectorizer:
    """
    Fit a TF-IDF vectorizer on the combined resume+job texts.

    Parameters
    ----------
    combined_texts : pd.Series
        Preprocessed combined text of resume + job description.

    Returns
    -------
    TfidfVectorizer
        Fitted vectorizer.
    """
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        sublinear_tf=True,   # apply log normalization
        dtype=np.float32,
    )
    vectorizer.fit(combined_texts)
    return vectorizer


def transform_texts(vectorizer: TfidfVectorizer, combined_texts: pd.Series):
    """
    Transform combined texts into TF-IDF feature matrix.

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse TF-IDF feature matrix (n_samples × max_features).
    """
    return vectorizer.transform(combined_texts)


def save_vectorizer(vectorizer: TfidfVectorizer, path: str = VECTORIZER_PATH):
    """Save the fitted vectorizer to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(vectorizer, path)
    print(f"  Vectorizer saved → {path}")


def load_vectorizer(path: str = VECTORIZER_PATH) -> TfidfVectorizer:
    """Load a previously saved vectorizer from disk."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Convenience: end-to-end feature extraction
# ---------------------------------------------------------------------------
def extract_features(df: pd.DataFrame, fit: bool = True, vectorizer=None):
    """
    End-to-end feature extraction.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'resume_clean' and 'job_clean' columns.
    fit : bool
        If True, fit a new vectorizer. If False, use the provided one.
    vectorizer : TfidfVectorizer or None
        Required when fit=False.

    Returns
    -------
    X : sparse matrix
        TF-IDF feature matrix.
    vectorizer : TfidfVectorizer
        The fitted (or provided) vectorizer.
    """
    combined = build_combined_text(df['resume_clean'], df['job_clean'])

    if fit:
        vectorizer = fit_vectorizer(combined)
        save_vectorizer(vectorizer)
    else:
        if vectorizer is None:
            vectorizer = load_vectorizer()

    X = transform_texts(vectorizer, combined)
    print(f"  Feature matrix shape: {X.shape}")
    return X, vectorizer


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load training data and demonstrate
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'training_data.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        X, vec = extract_features(df, fit=True)
        print(f"\nTop 20 features: {vec.get_feature_names_out()[:20].tolist()}")
    else:
        print("Run data_preparation.py first to create training_data.csv")
