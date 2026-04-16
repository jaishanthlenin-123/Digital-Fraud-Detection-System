"""
baseline_models.py
==================
Tier 1 — Baseline Models:
  • Logistic Regression  (stratified split, max_iter=1000)
  • Random Forest        (class_weight='balanced', n_estimators=100)

Both are trained on SMOTE-balanced training data and evaluated on the raw test set.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
def _print_report(name: str, y_test, y_pred, y_prob):
    """Print classification report and ROC-AUC."""
    auc = roc_auc_score(y_test, y_prob)
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"], digits=4))
    print(f"  ROC-AUC Score : {auc:.4f}")
    return auc


def plot_confusion_matrix(name: str, y_test, y_pred, ax=None):
    """Plot confusion matrix on a given Axes (or create one)."""
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legitimate", "Fraud"])
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix\n{name}", fontsize=11, fontweight="bold")
    return cm


# ──────────────────────────────────────────────
# LOGISTIC REGRESSION
# ──────────────────────────────────────────────
def train_logistic_regression(X_train, y_train, random_state: int = 42):
    """
    Train Logistic Regression with:
      - max_iter=1000 to ensure convergence
      - class_weight='balanced' as additional guard (SMOTE already handles imbalance)
      - solver='lbfgs' (efficient for binary classification)
    """
    print("\n[INFO] Training Logistic Regression...")
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print("[INFO] Logistic Regression training complete.")
    return model


# ──────────────────────────────────────────────
# RANDOM FOREST
# ──────────────────────────────────────────────
def train_random_forest(X_train, y_train, random_state: int = 42):
    """
    Train Random Forest with:
      - n_estimators=100
      - class_weight='balanced' — adjusts weights inversely proportional to class frequency
      - n_jobs=-1 — use all CPU cores
    """
    print("\n[INFO] Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        max_depth=None,        # Full depth for strong learners
        min_samples_leaf=2,    # Slight regularization against overfit
    )
    model.fit(X_train, y_train)
    print("[INFO] Random Forest training complete.")
    return model


# ──────────────────────────────────────────────
# EVALUATE BOTH BASELINES
# ──────────────────────────────────────────────
def evaluate_baselines(
    lr_model,
    rf_model,
    X_test,
    y_test,
    save_plots: bool = True,
):
    """
    Evaluate both baseline models.
    Returns a dict with {model_name: (auc, fpr, tpr, y_pred, y_prob)}.
    """
    results = {}

    models = [
        ("Logistic Regression", lr_model),
        ("Random Forest",       rf_model),
    ]

    # ── Confusion matrices side by side
    fig_cm, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig_cm.suptitle("Tier 1 Baseline — Confusion Matrices", fontsize=13, fontweight="bold")

    for i, (name, model) in enumerate(models):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc = _print_report(name, y_test, y_pred, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plot_confusion_matrix(name, y_test, y_pred, ax=axes[i])

        results[name] = {
            "auc":    auc,
            "fpr":    fpr,
            "tpr":    tpr,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "model":  model,
        }

    plt.tight_layout()
    if save_plots:
        fig_cm.savefig("baseline_confusion_matrices.png", dpi=150, bbox_inches="tight")
        print("\n[INFO] Saved: baseline_confusion_matrices.png")
    plt.show()

    return results


# ──────────────────────────────────────────────
# STANDALONE RUN
# ──────────────────────────────────────────────
def run_baseline_models(X_train_sm, X_test, y_train_sm, y_test):
    """Train and evaluate both Tier-1 baseline models. Returns results dict."""
    lr  = train_logistic_regression(X_train_sm, y_train_sm)
    rf  = train_random_forest(X_train_sm, y_train_sm)
    results = evaluate_baselines(lr, rf, X_test, y_test)
    return results


if __name__ == "__main__":
    # Quick integration test (uses synthetic data)
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=10_000, n_features=20,
                               weights=[0.97, 0.03], random_state=42)
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               stratify=y, random_state=42)
    from imblearn.over_sampling import SMOTE
    X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

    results = run_baseline_models(X_sm, X_te, y_sm, y_te)
    for name, r in results.items():
        print(f"{name:25s} — AUC: {r['auc']:.4f}")
