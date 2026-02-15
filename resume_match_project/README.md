# 📄 Resume–Job Match Predictor

A beginner-friendly Machine Learning system that predicts how well a resume matches a job description.

## Features

- **Match Score**: 0–100% match percentage
- **Fit Classification**: Strong / Moderate / Weak Match
- **Skill Gap Detection**: Lists missing skills ranked by importance
- **Model Comparison**: Logistic Regression vs Random Forest with cross-validation
- **Evaluation**: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC Curve
- **Streamlit App**: Interactive UI for resume upload and analysis

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9+ |
| ML | Scikit-learn |
| NLP | NLTK (tokenization, lemmatization, stopwords) |
| Feature Engineering | TF-IDF Vectorizer (3000 features, bigrams) |
| Visualization | Matplotlib, Seaborn |
| UI | Streamlit |
| PDF Parsing | PyPDF2 |

> **Note**: No transformers or external APIs used — fully offline and beginner-friendly.

## Project Structure

```
resume_match_project/
├── data/                    # Processed datasets (generated)
│   ├── training_data.csv
│   ├── resumes.csv
│   └── jobs.csv
├── models/                  # Saved model & vectorizer (generated)
│   ├── trained_model.pkl
│   ├── vectorizer.pkl
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── src/
│   ├── preprocessing.py     # NLP text preprocessing pipeline
│   ├── data_preparation.py  # Dataset loading & synthetic label generation
│   ├── feature_engineering.py # TF-IDF vectorization
│   ├── model_training.py    # Train & compare models
│   ├── evaluation.py        # Metrics, plots, hiring context interpretation
│   ├── skill_gap.py         # Skill extraction & gap detection
│   └── app.py               # Streamlit web interface
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare data (generate synthetic labels)
```bash
python src/data_preparation.py
```

### 3. Train models
```bash
python src/model_training.py
```

### 4. Evaluate
```bash
python src/evaluation.py
```

### 5. Launch the app
```bash
streamlit run src/app.py
```

## How It Works

### Synthetic Label Generation
Since we don't have real recruiter match labels, we generate them:
1. Pair each resume with random job descriptions
2. Compute TF-IDF cosine similarity between each pair
3. Assign labels based on thresholds:
   - **Strong Match** (label 2): similarity ≥ 0.30
   - **Moderate Match** (label 1): 0.15 ≤ similarity < 0.30
   - **Weak Match** (label 0): similarity < 0.15

### Model Pipeline
1. **Preprocessing**: lowercase → remove HTML/URLs → remove punctuation → tokenize → remove stopwords → lemmatize
2. **Features**: TF-IDF with `max_features=3000`, `ngram_range=(1,2)`, sublinear TF
3. **Models**: Logistic Regression and Random Forest (80/20 split, 5-fold CV, balanced class weights)
4. **Best model** selected by weighted F1 score

### Skill Gap Detection
- 200+ predefined tech and soft skill keywords
- TF-IDF importance ranking for missing skills
- Outputs matching skills and missing skills sorted by relevance

## Limitations

- Labels are **synthetic** (cosine similarity–based), not from real recruiter decisions
- TF-IDF captures keyword overlap but not semantic meaning
- Skill extraction relies on a predefined keyword list
- Not production-ready — intended as a learning project

## Future Improvements

- Use real labeled data from recruiters
- Add sentence embeddings (e.g., Sentence-BERT) for semantic similarity
- Expand skill ontology with industry-specific taxonomies
- Add experience-level matching (years of experience)
- Deploy as a cloud-hosted web app
