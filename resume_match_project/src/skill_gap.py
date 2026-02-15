"""
Skill Gap Detection Module
===========================
Identifies skills required in a job description that are missing from
a candidate's resume. Uses both a predefined skill keyword list and
TF-IDF importance ranking.
"""

import re
import sys
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_text

# ---------------------------------------------------------------------------
# Predefined skill keyword list (200+ common tech & soft skills)
# ---------------------------------------------------------------------------
SKILL_KEYWORDS = sorted(set([
    # Programming Languages
    "python", "java", "javascript", "typescript", "c", "cpp", "csharp",
    "ruby", "go", "golang", "rust", "swift", "kotlin", "php", "scala",
    "perl", "matlab", "r", "julia", "dart", "lua", "haskell", "sql",
    "html", "css", "sass", "less", "shell", "bash", "powershell",

    # Frameworks & Libraries
    "react", "angular", "vue", "svelte", "nextjs", "nuxtjs", "django",
    "flask", "fastapi", "spring", "springboot", "rails", "express",
    "nodejs", "dotnet", "laravel", "symfony", "bootstrap", "tailwind",
    "jquery", "tensorflow", "pytorch", "keras", "scikit", "sklearn",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "opencv",
    "flutter", "ionic", "xamarin", "electron",

    # Databases
    "mysql", "postgresql", "postgres", "mongodb", "redis", "elasticsearch",
    "cassandra", "dynamodb", "sqlite", "oracle", "mssql", "firebase",
    "neo4j", "mariadb", "couchdb",

    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "terraform",
    "ansible", "puppet", "chef", "cicd", "circleci", "github", "gitlab",
    "bitbucket", "heroku", "vercel", "netlify", "cloudformation",

    # Data & Analytics
    "spark", "hadoop", "hive", "kafka", "airflow", "tableau", "powerbi",
    "looker", "databricks", "snowflake", "bigquery", "redshift", "etl",
    "data warehouse", "data pipeline", "data lake",

    # AI / ML
    "machine learning", "deep learning", "nlp",
    "natural language processing", "computer vision", "reinforcement learning",
    "neural network", "regression", "classification", "clustering",
    "random forest", "xgboost", "lightgbm", "svm", "knn",
    "feature engineering", "model training", "hyperparameter tuning",

    # Tools & Practices
    "git", "linux", "unix", "windows", "macos", "jira", "confluence",
    "agile", "scrum", "kanban", "devops", "microservices", "rest",
    "graphql", "grpc", "api", "oauth", "jwt",
    "unit testing", "integration testing", "tdd", "bdd",
    "selenium", "cypress", "jest", "mocha", "pytest",

    # Soft Skills
    "communication", "leadership", "teamwork", "problem solving",
    "critical thinking", "time management", "project management",
    "analytical", "presentation", "negotiation", "mentoring",
    "collaboration", "adaptability", "creativity",

    # Certifications & Platforms
    "aws certified", "azure certified", "pmp", "scrum master",
    "cissp", "ceh", "comptia", "itil",

    # Other Technical
    "blockchain", "iot", "cybersecurity", "networking", "tcp",
    "http", "dns", "load balancer", "caching", "websocket",
    "design patterns", "oop", "functional programming",
    "data structures", "algorithms", "system design",
]))


def extract_skills_from_text(text: str) -> set:
    """
    Extract known skills from a text using the predefined keyword list.

    Parameters
    ----------
    text : str
        Raw or preprocessed text.

    Returns
    -------
    set of str
        Skills found in the text.
    """
    text_lower = text.lower()
    found = set()

    for skill in SKILL_KEYWORDS:
        # Use word boundary matching for single-word skills,
        # simple 'in' check for multi-word skills
        if ' ' in skill:
            if skill in text_lower:
                found.add(skill)
        else:
            if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
                found.add(skill)

    return found


def get_top_tfidf_terms(text: str, n_terms: int = 30) -> list:
    """
    Extract the most important terms from a single text using TF-IDF.

    Parameters
    ----------
    text : str
        Preprocessed text.
    n_terms : int
        Number of top terms to return.

    Returns
    -------
    list of (term, score) tuples sorted by importance.
    """
    clean = preprocess_text(text)
    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))

    # Need at least 2 documents for TF-IDF; use a dummy
    tfidf_matrix = vectorizer.fit_transform([clean, "dummy placeholder text"])
    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix[0].toarray().flatten()

    # Sort by score descending
    top_indices = scores.argsort()[::-1][:n_terms]
    terms = [(feature_names[i], round(float(scores[i]), 4)) for i in top_indices if scores[i] > 0]

    return terms


def detect_skill_gaps(resume_text: str, job_description: str) -> dict:
    """
    Detect missing skills by comparing the resume against the job description.

    Parameters
    ----------
    resume_text : str
        Raw resume text.
    job_description : str
        Raw job description text.

    Returns
    -------
    dict with keys:
        - 'job_skills': skills found in the job description
        - 'resume_skills': skills found in the resume
        - 'missing_skills': skills in job but not in resume
        - 'matching_skills': skills in both
        - 'missing_ranked': missing skills ranked by TF-IDF importance
    """
    job_skills = extract_skills_from_text(job_description)
    resume_skills = extract_skills_from_text(resume_text)

    missing = job_skills - resume_skills
    matching = job_skills & resume_skills

    # Rank missing skills by their TF-IDF importance in the job description
    if missing:
        job_tfidf_terms = get_top_tfidf_terms(job_description, n_terms=100)
        tfidf_dict = {term: score for term, score in job_tfidf_terms}

        # Score each missing skill (multi-word skills: check each word)
        scored_missing = []
        for skill in missing:
            skill_words = skill.split()
            score = max(tfidf_dict.get(w, 0.0) for w in skill_words) if skill_words else 0.0
            scored_missing.append((skill, score))

        # Sort by score descending
        scored_missing.sort(key=lambda x: x[1], reverse=True)
    else:
        scored_missing = []

    return {
        'job_skills': sorted(job_skills),
        'resume_skills': sorted(resume_skills),
        'missing_skills': sorted(missing),
        'matching_skills': sorted(matching),
        'missing_ranked': scored_missing,
    }


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample_resume = """
    Experienced Python developer with 3 years of experience.
    Skills: Python, Django, Flask, SQL, Git, REST APIs.
    Familiar with PostgreSQL and basic Docker usage.
    Strong communication and teamwork abilities.
    """

    sample_job = """
    We are looking for a Full Stack Developer with experience in:
    - Python, Django, React, JavaScript
    - PostgreSQL, Redis, Docker, Kubernetes
    - AWS (EC2, S3, Lambda)
    - CI/CD pipelines, Git, Agile/Scrum methodology
    - Strong problem-solving and communication skills
    """

    print("=" * 60)
    print("  Skill Gap Analysis Demo")
    print("=" * 60)

    result = detect_skill_gaps(sample_resume, sample_job)

    print(f"\n  Job requires {len(result['job_skills'])} skills: {result['job_skills']}")
    print(f"\n  Resume has {len(result['resume_skills'])} skills: {result['resume_skills']}")
    print(f"\n  ✓ Matching skills ({len(result['matching_skills'])}): {result['matching_skills']}")
    print(f"\n  ✗ Missing skills ({len(result['missing_skills'])}):")
    for skill, score in result['missing_ranked']:
        bar = "█" * int(score * 50)
        print(f"    • {skill:<25} (importance: {score:.3f}) {bar}")
