import logging
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

from src.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def train_model():
    train_path = PROCESSED_DATA_DIR / "train_2008_2023.parquet"
    test_path = PROCESSED_DATA_DIR / "test_2024.parquet"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Processed datasets not found at {train_path} or {test_path}. Run build_dataset.py first."
        )

    logging.info(f"Loading training data from {train_path}...")
    train_df = pd.read_parquet(train_path)

    logging.info(f"Loading 2024 test data from {test_path}...")
    test_df = pd.read_parquet(test_path)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    # Split 2008-2023 into Train (2008-2021) and Validation (2022-2023)
    train_split = train_df[train_df["year"] <= 2021]
    val_split = train_df[train_df["year"].isin([2022, 2023])]

    X_tr = train_split[FEATURE_COLUMNS]
    y_tr = train_split[TARGET_COLUMN]

    X_val = val_split[FEATURE_COLUMNS]
    y_val = val_split[TARGET_COLUMN]

    # Handle class imbalance if any
    neg_count = (y_tr == 0).sum()
    pos_count = (y_tr == 1).sum()
    scale_pos_weight = neg_count / max(1, pos_count)

    logging.info(f"Training split (2008-2021): {len(X_tr)} rows (Pos: {pos_count}, Neg: {neg_count})")
    logging.info(f"Validation split (2022-2023): {len(X_val)} rows (Pos: {(y_val == 1).sum()}, Neg: {(y_val == 0).sum()})")

    # Initialize XGBoost Classifier
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )

    logging.info("Training XGBoost Classifier...")
    model.fit(X_tr, y_tr)

    # Evaluate on validation data (2022-2023 holdout)
    logging.info("Evaluating on 2022-2023 validation data...")
    y_val_proba = model.predict_proba(X_val)[:, 1]
    y_val_pred = (y_val_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_val, y_val_proba)
    acc = accuracy_score(y_val, y_val_pred)
    prec = precision_score(y_val, y_val_pred, zero_division=0)
    rec = recall_score(y_val, y_val_pred, zero_division=0)
    f1 = f1_score(y_val, y_val_pred, zero_division=0)

    print("\n==================================================")
    print("      FLOOD RISK MODEL VALIDATION (2022-2023)     ")
    print("==================================================")
    print(f"ROC-AUC Score:      {auc:.4f}")
    print(f"Accuracy:           {acc:.4f}")
    print(f"Precision:          {prec:.4f}")
    print(f"Recall:             {rec:.4f}")
    print(f"F1 Score:           {f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_val_pred))
    print("\nClassification Report:")
    print(classification_report(y_val, y_val_pred, target_names=["No Flood", "Flood"]))

    # Retrain on full 2008-2023 dataset for production 2024 inference
    logging.info("Retraining final production model on full 2008-2023 dataset...")
    full_neg = (y_train == 0).sum()
    full_pos = (y_train == 1).sum()
    prod_model = XGBClassifier(
        n_estimators=350,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=full_neg / max(1, full_pos),
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )
    prod_model.fit(X_train, y_train)

    # Feature Importance
    importances = pd.Series(prod_model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\nFeature Importances (Full 2008-2023 Model):")
    for feat, imp in importances.items():
        print(f"  {feat:<22} : {imp:.4f}")

    # Save trained model and artifacts
    model_save_path = MODELS_DIR / "flood_xgboost_model.joblib"
    joblib.dump({
        "model": prod_model,
        "features": FEATURE_COLUMNS,
        "metrics": {"val_auc": auc, "val_f1": f1, "val_recall": rec, "val_precision": prec},
    }, model_save_path)
    logging.info(f"Production model saved successfully to {model_save_path}")


if __name__ == "__main__":
    train_model()
