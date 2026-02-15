"""
Evaluation Module
=================
Generates comprehensive evaluation metrics and visualizations for the
trained resume-job match prediction models.

Metrics:
    - Accuracy, Precision, Recall, F1 Score
    - Confusion Matrix (heatmap)
    - ROC Curve (One-vs-Rest for multi-class)
    - Hiring context interpretation of FP and FN
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import extract_features, load_vectorizer
from model_training import load_model, RANDOM_SEED, TEST_SIZE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'training_data.csv')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
LABEL_NAMES = ['Weak Match', 'Moderate Match', 'Strong Match']


def compute_metrics(y_true, y_pred):
    """Compute and print classification metrics."""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision (weighted)': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'Recall (weighted)': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'F1 Score (weighted)': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }

    print("\n" + "=" * 50)
    print("  Evaluation Metrics")
    print("=" * 50)
    for metric, value in metrics.items():
        print(f"  {metric:.<35} {value:.4f}")

    print(f"\n  Detailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, zero_division=0))

    return metrics


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
    )
    plt.title('Confusion Matrix — Resume-Job Match Prediction', fontsize=13, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=11)
    plt.ylabel('True Label', fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Confusion matrix saved → {save_path}")
    plt.close()

    return cm


def plot_roc_curve(y_true, y_proba, save_path=None):
    """
    Generate and save ROC curves (One-vs-Rest) for multi-class classification.

    Parameters
    ----------
    y_true : array-like
        True labels (0, 1, 2).
    y_proba : array-like of shape (n_samples, 3)
        Predicted probabilities for each class.
    """
    n_classes = 3
    y_bin = label_binarize(y_true, classes=[0, 1, 2])

    plt.figure(figsize=(8, 6))
    colors = ['#e74c3c', '#f39c12', '#27ae60']

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], lw=2,
                 label=f'{LABEL_NAMES[i]} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=11)
    plt.ylabel('True Positive Rate', fontsize=11)
    plt.title('ROC Curve (One-vs-Rest) — Resume-Job Match Prediction', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  ROC curve saved → {save_path}")
    plt.close()


def print_hiring_context():
    """Explain false positives and false negatives in the hiring context."""
    print("\n" + "=" * 60)
    print("  Interpretation in Hiring Context")
    print("=" * 60)

    print("""
  FALSE POSITIVE (FP):
  --------------------
  The model predicts a candidate is a "Strong Match" but they are
  actually a "Weak Match". In hiring, this means:
  → A recruiter would waste time reviewing an unqualified resume.
  → The candidate might get invited for an interview they're not suited for.
  → Cost: Wasted recruiter time, poor candidate experience.

  FALSE NEGATIVE (FN):
  --------------------
  The model predicts a candidate is a "Weak Match" but they are
  actually a "Strong Match". In hiring, this means:
  → A qualified candidate gets filtered out and never reviewed.
  → The company misses out on potentially great talent.
  → Cost: Lost talent, potential bias in the screening process.

  WHICH IS WORSE?
  ---------------
  In most hiring contexts, False Negatives are MORE costly because
  losing good candidates is harder to detect and recover from than
  reviewing a few extra resumes. A balanced model is ideal, but
  if forced to choose, minimizing FN (maximizing Recall) is usually
  preferred in initial screening stages.
    """)


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Resume-Job Match Predictor — Model Evaluation")
    print("=" * 60)

    # 1. Load data
    df = pd.read_csv(DATA_PATH)
    X, vectorizer = extract_features(df, fit=False, vectorizer=load_vectorizer())
    y = df['label'].values

    # 2. Reproduce train-test split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # 3. Load best model
    model = load_model()
    print(f"\n  Loaded model: {type(model).__name__}")

    # 4. Predict
    y_pred = model.predict(X_test)

    # 5. Metrics
    metrics = compute_metrics(y_test, y_pred)

    # 6. Confusion matrix
    cm_path = os.path.join(MODELS_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred, save_path=cm_path)

    # 7. ROC curve (if model supports predict_proba)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)
        roc_path = os.path.join(MODELS_DIR, 'roc_curve.png')
        plot_roc_curve(y_test, y_proba, save_path=roc_path)
    else:
        print("  ROC curve skipped (model does not support predict_proba).")

    # 8. Hiring context interpretation
    print_hiring_context()

    print("\n✓ Evaluation complete!")
    return metrics


if __name__ == "__main__":
    main()
