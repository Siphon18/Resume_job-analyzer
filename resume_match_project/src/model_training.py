"""
Model Training Module
=====================
Trains Logistic Regression and Random Forest classifiers on TF-IDF features,
performs cross-validation, compares models, and saves the best one.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import extract_features, load_vectorizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'training_data.csv')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'trained_model.pkl')

TEST_SIZE = 0.20
RANDOM_SEED = 42
CV_FOLDS = 5


def load_training_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the prepared training dataset."""
    print(f"Loading training data from {path}...")
    df = pd.read_csv(path)
    print(f"  Loaded {len(df)} samples with {df['label'].nunique()} classes.")
    return df


def train_and_compare(X_train, X_test, y_train, y_test):
    """
    Train Logistic Regression and Random Forest, compare with cross-validation.

    Returns
    -------
    best_model : trained sklearn estimator
    results : dict with training results for both models
    """
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
            class_weight='balanced',  # handle class imbalance
            C=1.0,
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=RANDOM_SEED,
            class_weight='balanced',
            n_jobs=-1,
        ),
    }

    results = {}
    best_model = None
    best_score = -1

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"  Training: {name}")
        print(f"{'='*50}")

        # Train
        model.fit(X_train, y_train)

        # Predict on test set
        y_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)

        # Cross-validation on training set
        cv_scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring='f1_weighted')

        print(f"  Test Accuracy:    {test_accuracy:.4f}")
        print(f"  CV F1 (weighted): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"\n  Classification Report:")
        label_map = {0: 'Weak Match', 1: 'Moderate Match', 2: 'Strong Match'}
        present_labels = sorted(set(y_test) | set(y_pred))
        present_names = [label_map[l] for l in present_labels]
        report = classification_report(
            y_test, y_pred,
            labels=present_labels,
            target_names=present_names,
            zero_division=0
        )
        print(report)

        results[name] = {
            'model': model,
            'test_accuracy': test_accuracy,
            'cv_f1_mean': cv_scores.mean(),
            'cv_f1_std': cv_scores.std(),
            'y_pred': y_pred,
            'report': report,
        }

        # Track best model by CV F1
        if cv_scores.mean() > best_score:
            best_score = cv_scores.mean()
            best_model = model

    return best_model, results


def save_model(model, path: str = MODEL_PATH):
    """Save the trained model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"\n  Best model saved → {path}")


def load_model(path: str = MODEL_PATH):
    """Load a previously saved model."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Resume-Job Match Predictor — Model Training")
    print("=" * 60)

    # 1. Load data
    df = load_training_data()

    # 2. Extract features
    print("\nExtracting TF-IDF features...")
    X, vectorizer = extract_features(df, fit=True)
    y = df['label'].values

    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\n  Train: {X_train.shape[0]} samples")
    print(f"  Test:  {X_test.shape[0]} samples")

    # 4. Train & compare models
    best_model, results = train_and_compare(X_train, X_test, y_train, y_test)

    # 5. Save the best model
    save_model(best_model)

    # 6. Summary
    print("\n" + "=" * 60)
    print("  Model Comparison Summary")
    print("=" * 60)
    for name, res in results.items():
        print(f"  {name}:")
        print(f"    Test Accuracy:    {res['test_accuracy']:.4f}")
        print(f"    CV F1 (weighted): {res['cv_f1_mean']:.4f} ± {res['cv_f1_std']:.4f}")
        is_best = " ← BEST" if res['model'] is best_model else ""
        print(f"    {is_best}")

    print("\n✓ Model training complete!")

    # Return for use by other modules
    return best_model, results, X_test, y_test


if __name__ == "__main__":
    main()
