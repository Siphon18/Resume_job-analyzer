"""
Data Preparation Module
=======================
Loads the raw resume and job datasets, creates synthetic resume-job pairs,
computes cosine similarity to generate match/no-match labels, and saves
a ready-to-train dataset.

NOTE: Labels are SYNTHETIC — computed from TF-IDF cosine similarity, not
from real recruiter decisions. This is clearly documented as required.
"""

import os
import sys
import random
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Add parent directory to path so we can import preprocessing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_text

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESUME_CSV = os.path.join(os.path.dirname(__file__), '..', '..', 'Dataset', 'Resume', 'Resume.csv')
JOBS_CSV = os.path.join(os.path.dirname(__file__), '..', '..', 'Dataset', 'job_title_des.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RANDOM_SEED = 42

# How many samples to keep (to keep training manageable)
MAX_RESUMES = 500
MAX_JOBS = 500
PAIRS_PER_RESUME = 4  # number of job pairings per resume

# Similarity thresholds for labeling
HIGH_THRESHOLD = 0.12   # >= this → Strong Match (label 2)
MID_THRESHOLD = 0.06    # >= this → Moderate Match (label 1)
                         # < MID_THRESHOLD → Weak Match (label 0)


def load_resumes(path: str = RESUME_CSV, max_rows: int = MAX_RESUMES) -> pd.DataFrame:
    """Load and sample resumes from the CSV."""
    print(f"[1/6] Loading resumes from {path}...")
    df = pd.read_csv(path, encoding='utf-8', on_bad_lines='skip')
    df = df[['Resume_str', 'Category']].dropna().reset_index(drop=True)
    df.columns = ['resume_text', 'resume_category']

    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"    Loaded {len(df)} resumes across {df['resume_category'].nunique()} categories.")
    return df


def load_jobs(path: str = JOBS_CSV, max_rows: int = MAX_JOBS) -> pd.DataFrame:
    """Load and sample job descriptions from the CSV."""
    print(f"[2/6] Loading jobs from {path}...")
    df = pd.read_csv(path, encoding='utf-8', on_bad_lines='skip')
    df = df[['Job Title', 'Job Description']].dropna().reset_index(drop=True)
    df.columns = ['job_title', 'job_description']

    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"    Loaded {len(df)} job descriptions across {df['job_title'].nunique()} titles.")
    return df


def create_pairs(resumes_df: pd.DataFrame, jobs_df: pd.DataFrame,
                 pairs_per_resume: int = PAIRS_PER_RESUME) -> pd.DataFrame:
    """
    Create resume-job pairs by randomly assigning jobs to each resume.
    Each resume gets `pairs_per_resume` random job pairings.
    """
    print(f"[3/6] Creating resume-job pairs ({pairs_per_resume} jobs per resume)...")
    random.seed(RANDOM_SEED)

    pairs = []
    job_indices = list(jobs_df.index)

    for r_idx in resumes_df.index:
        selected_jobs = random.sample(job_indices, min(pairs_per_resume, len(job_indices)))
        for j_idx in selected_jobs:
            pairs.append({
                'resume_text': resumes_df.loc[r_idx, 'resume_text'],
                'resume_category': resumes_df.loc[r_idx, 'resume_category'],
                'job_title': jobs_df.loc[j_idx, 'job_title'],
                'job_description': jobs_df.loc[j_idx, 'job_description'],
            })

    df = pd.DataFrame(pairs)
    print(f"    Created {len(df)} resume-job pairs.")
    return df


def preprocess_pair_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Apply NLP preprocessing to both resume and job texts."""
    print("[4/6] Preprocessing texts (this may take a minute)...")
    df = df.copy()
    df['resume_clean'] = df['resume_text'].apply(preprocess_text)
    df['job_clean'] = df['job_description'].apply(preprocess_text)

    # Drop any rows where preprocessing produced empty strings
    df = df[(df['resume_clean'].str.len() > 0) & (df['job_clean'].str.len() > 0)]
    df = df.reset_index(drop=True)
    print(f"    Preprocessed {len(df)} pairs.")
    return df


def compute_similarity_and_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute TF-IDF cosine similarity between each resume-job pair
    and assign synthetic labels.

    Label mapping:
        0 = Weak Match     (similarity < 0.15)
        1 = Moderate Match  (0.15 <= similarity < 0.30)
        2 = Strong Match    (similarity >= 0.30)
    """
    print("[5/6] Computing cosine similarity and assigning labels...")
    df = df.copy()

    # Fit TF-IDF on all texts together for consistent vocabulary
    all_texts = pd.concat([df['resume_clean'], df['job_clean']]).tolist()
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    tfidf.fit(all_texts)

    # Transform each pair
    resume_vectors = tfidf.transform(df['resume_clean'])
    job_vectors = tfidf.transform(df['job_clean'])

    # Row-wise cosine similarity
    similarities = []
    for i in range(len(df)):
        sim = cosine_similarity(resume_vectors[i], job_vectors[i])[0][0]
        similarities.append(round(sim, 4))

    df['similarity_score'] = similarities

    # Assign labels
    df['label'] = df['similarity_score'].apply(
        lambda s: 2 if s >= HIGH_THRESHOLD else (1 if s >= MID_THRESHOLD else 0)
    )

    label_names = {0: 'Weak Match', 1: 'Moderate Match', 2: 'Strong Match'}
    df['label_name'] = df['label'].map(label_names)

    print(f"    Label distribution:")
    for label, name in label_names.items():
        count = (df['label'] == label).sum()
        pct = count / len(df) * 100
        print(f"      {name}: {count} ({pct:.1f}%)")

    return df


def save_data(df: pd.DataFrame, output_dir: str = OUTPUT_DIR):
    """Save the training dataset and cleaned sub-datasets."""
    os.makedirs(output_dir, exist_ok=True)

    # Save full training data
    train_path = os.path.join(output_dir, 'training_data.csv')
    df.to_csv(train_path, index=False)
    print(f"[6/6] Saved training data → {train_path} ({len(df)} rows)")

    # Also save cleaned resumes and jobs for reference
    resumes_path = os.path.join(output_dir, 'resumes.csv')
    jobs_path = os.path.join(output_dir, 'jobs.csv')

    resumes_unique = df[['resume_text', 'resume_category', 'resume_clean']].drop_duplicates(
        subset='resume_text'
    ).reset_index(drop=True)
    resumes_unique.to_csv(resumes_path, index=False)

    jobs_unique = df[['job_title', 'job_description', 'job_clean']].drop_duplicates(
        subset='job_description'
    ).reset_index(drop=True)
    jobs_unique.to_csv(jobs_path, index=False)

    print(f"    Saved {len(resumes_unique)} unique resumes → {resumes_path}")
    print(f"    Saved {len(jobs_unique)} unique jobs    → {jobs_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Resume-Job Match Predictor — Data Preparation")
    print("  NOTE: Labels are SYNTHETIC (cosine similarity based)")
    print("=" * 60)

    resumes = load_resumes()
    jobs = load_jobs()
    pairs = create_pairs(resumes, jobs)
    pairs = preprocess_pair_texts(pairs)
    pairs = compute_similarity_and_labels(pairs)
    save_data(pairs)

    print("\n✓ Data preparation complete!")


if __name__ == "__main__":
    main()
