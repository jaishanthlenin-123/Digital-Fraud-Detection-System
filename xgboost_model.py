"""
xgboost_model.py
================
Tier 2 — Strong Tabular Model: XGBoost Classifier

Key design choices:
  • scale_pos_weight  — handles class imbalance WITHOUT SMOTE (avoids synthetic data leakage risk)
  • eval_metric='aucpr' — area under Precision-Recall curve (better for imbalanced data than AUC-ROC)
  • early_stopping_rounds on a validation split from training data
  • Top-15 feature importances plotted by 'gain'
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    import xgboost as xgb
except ImportError:
    raise ImportError("XGBoost not installed. Run: pip install xgboost")


# ──────────────────────────────────────────────
# COMPUTE scale_pos_weight
# ──────────────────────────────────────────────
def compute_scale_pos_weight(y_train) -> float:
    """
    scale_pos_weight = count(negative) / count(positive)
    Tells XGBoost how much more to penalize missing a fraud vs a legit transaction.
    """
    neg = np.sum(y_train == 0)
    pos = np.sum(y_train == 1)
    spw = neg / pos
    print(f"[INFO] scale_pos_weight = {neg:,} / {pos:,} = {spw:.2f}")
    return spw


# ──────────────────────────────────────────────
# TRAIN XGBoost
# ──────────────────────────────────────────────
def train_xgboost(
    X_train,
    y_train,
    random_state: int = 42,
    use_gpu: bool = False,
):
    """
    Train XGBoost with:
      - scale_pos_weight for imbalance handling
      - eval_metric='aucpr' (precision-recall AUC — better than log-loss for fraud)
      - early stopping on internal validation split
    """
    print("\n[INFO] Training XGBoost Classifier...")

    spw = compute_scale_pos_weight(y_train)

    # Hold out 10% of training data for early-stopping eval
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=0.10,
        stratify=y_train,
        random_state=random_state,
    )

    device = "cuda" if use_gpu else "cpu"

    model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw * 1.5,
        
        min_child_weight=1,
        gamma=0.1,
        eval_metric="aucpr",          # Precision-Recall AUC
        use_label_encoder=False,
        random_state=random_state,
        device=device,
        early_stopping_rounds=30,     # Stop if AUCPR doesn't improve for 30 rounds
        verbosity=1,
    )

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    best_iter = model.best_iteration
    print(f"[INFO] Best iteration: {best_iter}")
    print("[INFO] XGBoost training complete.")
    return model


# ──────────────────────────────────────────────
# EVALUATE XGBoost
# ──────────────────────────────────────────────
def evaluate_xgboost(model, X_test, y_test, save_plots: bool = True):
    """
    Evaluate XGBoost, print classification report, ROC-AUC, PR-AUC.
    Returns result dict compatible with evaluate.py's combined ROC plot.
    """
    y_prob = model.predict_proba(X_test)[:, 1]

    # 🔥 Lower threshold to catch more fraud
    threshold = 0.4
    y_pred = (y_prob > threshold).astype(int)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr  = average_precision_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    print(f"\n{'='*55}")
    print("  XGBoost Classifier")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"], digits=4))
    print(f"  ROC-AUC Score       : {auc_roc:.4f}")
    print(f"  PR-AUC  Score       : {auc_pr:.4f}")

    # Confusion matrix
    fig_cm, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Fraud"]).plot(
        ax=ax, colorbar=False, cmap="Oranges"
    )
    ax.set_title("Confusion Matrix — XGBoost", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_plots:
        fig_cm.savefig("xgboost_confusion_matrix.png", dpi=150, bbox_inches="tight")
        print("[INFO] Saved: xgboost_confusion_matrix.png")
    plt.show()

    return {
        "auc":    auc_roc,
        "fpr":    fpr,
        "tpr":    tpr,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "model":  model,
    }


# ──────────────────────────────────────────────
# FEATURE IMPORTANCE — TOP 15 by GAIN
# ──────────────────────────────────────────────
def plot_feature_importance(
    model,
    feature_names: list,
    top_n: int = 15,
    save_plots: bool = True,
):
    """
    Plot top-N features by 'gain' importance.
    Gain = the average improvement in loss brought by splits on that feature.
    This is more meaningful than 'weight' (split count) for fraud detection.
    """
    # Get raw booster importances
    booster = model.get_booster()
    scores = booster.get_score(importance_type="gain")

    if not scores:
        print("[WARNING] No feature importance scores found (model may not have split on features).")
        return

    # Map f0, f1,… → actual feature names if needed
    if feature_names and list(scores.keys())[0].startswith("f"):
        scores = {
            feature_names[int(k[1:])]: v
            for k, v in scores.items()
            if int(k[1:]) < len(feature_names)
        }

    importance_df = (
        pd.DataFrame.from_dict(scores, orient="index", columns=["gain"])
        .sort_values("gain", ascending=False)
        .head(top_n)
        .sort_values("gain", ascending=True)   # ascending for horizontal bar
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(
        importance_df.index,
        importance_df["gain"],
        color=plt.cm.YlOrRd(np.linspace(0.35, 0.9, len(importance_df))),
        edgecolor="white",
        linewidth=0.5,
    )

    # Annotate gain values
    for bar, val in zip(bars, importance_df["gain"]):
        ax.text(
            bar.get_width() + importance_df["gain"].max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.0f}",
            va="center", ha="left", fontsize=8.5,
        )

    ax.set_xlabel("Gain (avg. loss reduction per split)", fontsize=11)
    ax.set_title(
        f"XGBoost — Top {top_n} Feature Importances by Gain",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()

    if save_plots:
        fig.savefig("xgboost_feature_importance.png", dpi=150, bbox_inches="tight")
        print("[INFO] Saved: xgboost_feature_importance.png")
    plt.show()
    return importance_df


# ──────────────────────────────────────────────
# STANDALONE ENTRY POINT
# ──────────────────────────────────────────────
def run_xgboost(X_train, X_test, y_train, y_test, feature_names: list = None,
                use_gpu: bool = False):
    """Train + evaluate XGBoost. Returns result dict."""
    model   = train_xgboost(X_train, y_train, use_gpu=use_gpu)
    result  = evaluate_xgboost(model, X_test, y_test)
    if feature_names:
        plot_feature_importance(model, feature_names)
    return result


if __name__ == "__main__":
    # Smoke test with synthetic data
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    X, y = make_classification(n_samples=20_000, n_features=25,
                               weights=[0.97, 0.03], random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               stratify=y, random_state=42)
    feat_names = [f"feature_{i}" for i in range(X.shape[1])]

    result = run_xgboost(X_tr, X_te, y_tr, y_te, feature_names=feat_names)
    print(f"\nXGBoost ROC-AUC: {result['auc']:.4f}")
