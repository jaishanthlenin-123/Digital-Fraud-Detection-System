"""
evaluate.py
===========
Centralised evaluation module for the fraud detection pipeline.

Provides:
  • Combined ROC curve plot   — all models on one figure
  • Per-model confusion matrices
  • Final summary table       — ROC-AUC scores ranked by performance
  • Pretty console output
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# COLOUR PALETTE — consistent across all plots
# ─────────────────────────────────────────────────────────────
MODEL_COLORS = {
    "Logistic Regression": "#4e79a7",
    "Random Forest":       "#f28e2b",
    "XGBoost":             "#e15759",
}
MODEL_ORDER = ["Logistic Regression", "Random Forest", "XGBoost"]


# ─────────────────────────────────────────────────────────────
# 1. COMBINED ROC CURVE
# ─────────────────────────────────────────────────────────────
def plot_combined_roc(results: dict, save_path: str = "combined_roc_curve.png"):
    """
    Plot ROC curves for all models on a single figure.

    Args:
        results: {model_name: {'auc': float, 'fpr': array, 'tpr': array, ...}}
        save_path: file to save the figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Diagonal reference line
    ax.plot([0, 1], [0, 1], color="#cccccc", linestyle="--", linewidth=1.2,
            label="Random Classifier (AUC = 0.50)")

    for name in MODEL_ORDER:
        if name not in results:
            continue
        r = results[name]
        color = MODEL_COLORS.get(name, "#333333")
        ax.plot(
            r["fpr"], r["tpr"],
            color=color, linewidth=2.2,
            label=f"{name}  (AUC = {r['auc']:.4f})",
        )
        # Shade under curve subtly
        ax.fill_between(r["fpr"], r["tpr"], alpha=0.06, color=color)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Fraud Detection Models (All Tiers)", fontsize=13, fontweight="bold", pad=14)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
# 2. ALL CONFUSION MATRICES (grid)
# ─────────────────────────────────────────────────────────────
def plot_all_confusion_matrices(results: dict, save_path: str = "all_confusion_matrices.png"):
    """Plot one confusion matrix per model in a horizontal grid."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    cmap_map = {
        "Logistic Regression": "Blues",
        "Random Forest":       "Oranges",
        "XGBoost":             "Reds",
    }

    for ax, name in zip(axes, MODEL_ORDER):
        if name not in results:
            continue
        r = results[name]
        cm = confusion_matrix(r["y_test"], r["y_pred"])
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Legitimate", "Fraud"],
        )
        disp.plot(ax=ax, colorbar=False, cmap=cmap_map.get(name, "Blues"))
        ax.set_title(f"{name}", fontsize=11, fontweight="bold")

    fig.suptitle("Confusion Matrices — All Models", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
# 3. SUMMARY TABLE
# ─────────────────────────────────────────────────────────────
def print_summary_table(results: dict) -> pd.DataFrame:
    """
    Print and return a ranked summary DataFrame of ROC-AUC scores.
    """
    rows = []
    for name in MODEL_ORDER:
        if name not in results:
            continue
        r = results[name]
        rows.append({"Model": name, "ROC-AUC": r["auc"]})

    summary = (
        pd.DataFrame(rows)
        .sort_values("ROC-AUC", ascending=False)
        .reset_index(drop=True)
    )
    summary.index += 1   # rank starts at 1
    summary.index.name = "Rank"

    # Format for display
    summary["ROC-AUC"] = summary["ROC-AUC"].map("{:.4f}".format)
    summary["Tier"] = summary["Model"].map({
        "Logistic Regression": "Tier 1 — Baseline",
        "Random Forest":       "Tier 1 — Baseline",
        "XGBoost":             "Tier 2 — Tabular",
    })

    print("\n" + "=" * 55)
    print("  FINAL MODEL SUMMARY — ROC-AUC SCORES")
    print("=" * 55)
    print(summary.to_string())
    print("=" * 55 + "\n")
    return summary


# ─────────────────────────────────────────────────────────────
# 4. MASTER EVALUATION RUNNER
# ─────────────────────────────────────────────────────────────
def run_evaluation(results: dict, y_test) -> pd.DataFrame:
    """
    Top-level evaluation function called by main.py.

    Args:
        results : dict of {model_name: {auc, fpr, tpr, y_pred, y_prob, model}}
        y_test  : ground-truth labels

    Injects y_test into each result so confusion matrices can be computed here.
    """
    # Inject y_test into every result entry
    for name in results:
        results[name]["y_test"] = y_test

    # Recompute FPR/TPR if not already present
    for name in results:
        r = results[name]
        if "fpr" not in r or r["fpr"] is None:
            r["fpr"], r["tpr"], _ = roc_curve(y_test, r["y_prob"])
        if "auc" not in r or r["auc"] is None:
            r["auc"] = roc_auc_score(y_test, r["y_prob"])

    plot_combined_roc(results)
    plot_all_confusion_matrices(results)
    summary = print_summary_table(results)
    return summary


# ─────────────────────────────────────────────────────────────
# STANDALONE SMOKE TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_curve, roc_auc_score

    X, y = make_classification(n_samples=10_000, n_features=20,
                               weights=[0.97, 0.03], random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               stratify=y, random_state=42)

    # Dummy results
    res = {}
    for name, clf in [
        ("Logistic Regression", LogisticRegression(max_iter=200)),
        ("Random Forest",       RandomForestClassifier(n_estimators=50)),
    ]:
        clf.fit(X_tr, y_tr)
        prob  = clf.predict_proba(X_te)[:, 1]
        pred  = clf.predict(X_te)
        fpr, tpr, _ = roc_curve(y_te, prob)
        res[name] = {
            "auc": roc_auc_score(y_te, prob),
            "fpr": fpr, "tpr": tpr,
            "y_pred": pred, "y_prob": prob,
        }

    run_evaluation(res, y_te)
