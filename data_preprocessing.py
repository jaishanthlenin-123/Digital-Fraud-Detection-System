"""
data_preprocessing.py
======================
Handles loading, cleaning, feature engineering, and splitting the fraud detection dataset.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    print(f"[INFO] Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    return df


# ──────────────────────────────────────────────
# 2. INSPECT & CLEAN
# ──────────────────────────────────────────────
def inspect_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[INFO] Checking for missing values...")
    null_counts = df.isnull().sum()

    if null_counts.sum() == 0:
        print("[INFO] No missing values found.")
    else:
        print(f"[WARNING] Missing values detected:\n{null_counts[null_counts > 0]}")
        df = df.dropna()
        print(f"[INFO] Dropped rows with nulls. New shape: {df.shape}")

    target_col = _detect_target(df)
    print(f"\n[INFO] Target column detected: '{target_col}'")

    fraud_count = df[target_col].sum()
    legit_count = len(df) - fraud_count
    ratio = fraud_count / len(df) * 100

    print(f"[INFO] Class distribution — Legitimate: {legit_count:,}  |  Fraud: {fraud_count:,}  |  Fraud ratio: {ratio:.2f}%")

    if target_col != "Class":
        df = df.rename(columns={target_col: "Class"})

    return df


def _detect_target(df: pd.DataFrame) -> str:
    candidates = ["Class", "isFraud", "fraud", "label", "Fraud", "is_fraud"]
    for col in candidates:
        if col in df.columns:
            return col
    return df.columns[-1]


# ──────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ──────────────────────────────────────────────
def preprocess_features(df: pd.DataFrame) -> tuple:
    print("\n[INFO] Preprocessing features...")

    # Separate target
    y = df["Class"].values
    X = df.drop(columns=["Class"])

    # 🔥 DROP USELESS IDENTIFIERS
    drop_cols = ["Transaction_ID", "User_ID"]
    X = X.drop(columns=[c for c in drop_cols if c in X.columns], errors="ignore")
    print(f"[INFO] Dropped identifier columns: {drop_cols}")

    # 🔥 REMOVE LEAKAGE FEATURES
    leakage_cols = ["Risk_Score", "Previous_Fraudulent_Activity"]
    X = X.drop(columns=[c for c in leakage_cols if c in X.columns], errors="ignore")
    print(f"[INFO] Dropped leakage columns: {leakage_cols}")

    # 🔥 HANDLE TIMESTAMP
    if "Timestamp" in X.columns:
        print("[INFO] Extracting features from Timestamp...")
        X["Timestamp"] = pd.to_datetime(X["Timestamp"], errors="coerce")

        X["hour"] = X["Timestamp"].dt.hour
        X["day_of_week"] = X["Timestamp"].dt.dayofweek
        X["is_night"] = X["hour"].apply(lambda x: 1 if x < 6 or x > 22 else 0)

        X = X.drop(columns=["Timestamp"])

    # 🔥 ENCODE SELECTED CATEGORICAL FEATURES
    safe_cats = [
        "Transaction_Type",
        "Device_Type",
        "Location",
        "Merchant_Category",
        "Card_Type",
        "Authentication_Method"
    ]

    cat_cols = [c for c in safe_cats if c in X.columns]

    if cat_cols:
        print(f"[INFO] Encoding categorical columns: {cat_cols}")
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # 🔥 SCALE NUMERIC FEATURES
    scale_cols = [c for c in X.columns if "amount" in c.lower()]

    if scale_cols:
        scaler = StandardScaler()
        X[scale_cols] = scaler.fit_transform(X[scale_cols])
        print(f"[INFO] StandardScaler applied to: {scale_cols}")
        

    # Ensure numeric
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    print(f"[INFO] Final feature matrix shape: {X.shape}")

    return X, y


# ──────────────────────────────────────────────
# 4. SPLIT DATA
# ──────────────────────────────────────────────
def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    print(f"\n[INFO] Performing stratified train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    print(f"[INFO] Train size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────
# 5. SMOTE
# ──────────────────────────────────────────────
def apply_smote(X_train, y_train):
    print("\n[INFO] Applying SMOTE...")

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print("[INFO] SMOTE applied successfully.")
    return X_resampled, y_resampled


# ──────────────────────────────────────────────
# 6. MAIN PIPELINE
# ──────────────────────────────────────────────
def run_preprocessing(filepath: str):

    df = load_data(filepath)
    df = inspect_and_clean(df)

    X, y = preprocess_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    # 🔥 APPLY SMOTE ONLY IF HIGHLY IMBALANCED
    fraud_ratio = np.mean(y_train)

    if fraud_ratio < 0.1:
        print("[INFO] Applying SMOTE (imbalanced data)...")
        X_train_sm, y_train_sm = apply_smote(X_train, y_train)
    else:
        print("[INFO] Balanced dataset — skipping SMOTE")
        X_train_sm, y_train_sm = X_train, y_train

    feature_names = list(X.columns)

    print("\n[INFO] Preprocessing complete.\n")

    return X_train_sm, X_test, y_train_sm, y_test, feature_names


# ──────────────────────────────────────────────
# TEST RUN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    DATA_PATH = "fraud_transactions.csv"
    X_train_sm, X_test, y_train_sm, y_test, features = run_preprocessing(DATA_PATH)

    print("Train:", X_train_sm.shape)
    print("Test :", X_test.shape)
