"""
main.py
=======
Master orchestrator for the Digital Payment Fraud Detection System.
Runs all 5 steps end-to-end in the correct order:

  Step 1 — Data Preprocessing  (load, clean, scale, SMOTE, split)
  Step 2 — Logistic Regression  (Tier 1 baseline)
  Step 3 — Random Forest        (Tier 1 baseline)
  Step 4 — XGBoost              (Tier 2 strong tabular model)
  Step 5 — Evaluation           (combined ROC, confusion matrices, summary table)

Usage (local or Colab):
  python main.py --data path/to/fraud_transactions.csv
  python main.py --data path/to/fraud_transactions.csv --gpu   # enable XGBoost GPU
"""

import argparse
import time
import warnings
warnings.filterwarnings("ignore")

# ── Project modules ──────────────────────────────────────────
from data_preprocessing import run_preprocessing
from baseline_models     import train_logistic_regression, train_random_forest, evaluate_baselines
from xgboost_model       import run_xgboost
from evaluate            import run_evaluation


# ─────────────────────────────────────────────────────────────
# BANNER
# ─────────────────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════════════════╗
║     Digital Payment Fraud Detection System                   ║
║     3-Tier ML Pipeline  |  Binary Classification            ║
╚══════════════════════════════════════════════════════════════╝
"""


def _step(n: int, title: str):
    print(f"\n{'─'*60}")
    print(f"  STEP {n}  —  {title}")
    print(f"{'─'*60}")


# ─────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────
def run_pipeline(data_path: str, use_gpu: bool = False):
    t0 = time.time()
    print(BANNER)

    # ──────────────────────────────────────────
    # STEP 1 — Preprocessing
    # ──────────────────────────────────────────
    _step(1, "DATA PREPROCESSING")
    X_train_sm, X_test, y_train_sm, y_test, feature_names = run_preprocessing(data_path)

    # ──────────────────────────────────────────
    # STEP 2 — Logistic Regression
    # ──────────────────────────────────────────
    _step(2, "LOGISTIC REGRESSION (Tier 1 Baseline)")
    lr_model = train_logistic_regression(X_train_sm, y_train_sm)

    # ──────────────────────────────────────────
    # STEP 3 — Random Forest
    # ──────────────────────────────────────────
    _step(3, "RANDOM FOREST (Tier 1 Baseline)")
    rf_model = train_random_forest(X_train_sm, y_train_sm)

    # Evaluate both baselines together
    baseline_results = evaluate_baselines(lr_model, rf_model, X_test, y_test)

    # ──────────────────────────────────────────
    # STEP 4 — XGBoost
    # ──────────────────────────────────────────
    _step(4, "XGBOOST CLASSIFIER (Tier 2 — Strong Tabular Model)")
    # Note: XGBoost uses scale_pos_weight on the RAW (non-SMOTE) training data
    # to avoid double-correction. If you only have SMOTE data, pass X_train_sm.
    xgb_result = run_xgboost(
        X_train_sm, X_test,
        y_train_sm, y_test,
        feature_names=feature_names,
        use_gpu=use_gpu,
    )
    import joblib

    # 🔥 Save trained model
    joblib.dump(xgb_result["model"], "fraud_model.pkl")

    # 🔥 Save feature names (VERY IMPORTANT for API)
    joblib.dump(feature_names, "feature_names.pkl")

    print("[INFO] Model and feature names saved successfully")

    # ──────────────────────────────────────────
    # STEP 5 — Combined Evaluation
    # ──────────────────────────────────────────
    _step(5, "COMBINED EVALUATION")

    # Merge all results into one dict for evaluate.py
    all_results = {**baseline_results, "XGBoost": xgb_result}
    summary = run_evaluation(all_results, y_test)

    # ──────────────────────────────────────────
    # DONE
    # ──────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n✅ Pipeline complete in {elapsed:.1f}s")
    print("\nGenerated artefacts:")
    print("  📊 baseline_confusion_matrices.png")
    print("  📊 xgboost_confusion_matrix.png")
    print("  📊 xgboost_feature_importance.png")
    print("  📊 combined_roc_curve.png")
    print("  📊 all_confusion_matrices.png")
    print()

    return all_results, summary


# ─────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Digital Payment Fraud Detection — ML Pipeline"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="fraud_transactions.csv",
        help="Path to the fraud detection CSV dataset",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Enable GPU acceleration for XGBoost (requires CUDA)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results, summary = run_pipeline(data_path=args.data, use_gpu=args.gpu)
