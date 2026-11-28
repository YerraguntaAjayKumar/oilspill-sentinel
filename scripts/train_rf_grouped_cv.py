
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_FILE = r"results\rf_dataset\rf_training_data_v2.csv"
OUTPUT_DIR = r"results\rf_dataset"
MODEL_DIR = r"models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "oil_spill_random_forest.joblib"
)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

FEATURES = [
    "area_pixels",
    "width_pixels",
    "height_pixels",
    "aspect_ratio",
    "perimeter_pixels",
    "compactness",
    "touches_edge",
    "relative_dark_contrast",
    "relative_std",
    "relative_p10",
    "relative_p90",
    "coefficient_variation"
]

X = df[FEATURES].astype(float)
y = df["label"].astype(int)

# Keep all regions from the same image in one group.
if "image" not in df.columns:
    raise ValueError(
        "The dataset has no image column. "
        "Rebuild it while retaining image identifiers."
    )

groups = df["image"]

print("DATASET")
print("-------")
print("Total regions:", len(df))
print("Oil candidates:", int((y == 1).sum()))
print("Look-alike regions:", int((y == 0).sum()))
print("Unique image groups:", groups.nunique())
print("Number of features:", len(FEATURES))

# --------------------------------------------------
# GROUPED CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = np.full(len(df), np.nan)
fold_rows = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    fold_model = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    fold_model.fit(X_train, y_train)

    probabilities = fold_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    oof_probabilities[test_idx] = probabilities

    fold_precision = precision_score(
        y_test, predictions, zero_division=0
    )

    fold_recall = recall_score(
        y_test, predictions, zero_division=0
    )

    fold_f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    fold_auc = (
        roc_auc_score(y_test, probabilities)
        if y_test.nunique() == 2
        else np.nan
    )

    fold_rows.append({
        "fold": fold,
        "train_regions": len(train_idx),
        "test_regions": len(test_idx),
        "test_oil_regions": int((y_test == 1).sum()),
        "test_lookalike_regions": int((y_test == 0).sum()),
        "precision": fold_precision,
        "recall": fold_recall,
        "f1": fold_f1,
        "roc_auc": fold_auc
    })

    print(
        f"Fold {fold}: "
        f"test={len(test_idx)}, "
        f"oil={int((y_test == 1).sum())}, "
        f"look-alike={int((y_test == 0).sum())}, "
        f"F1={fold_f1:.3f}"
    )

if np.isnan(oof_probabilities).any():
    raise ValueError(
        "Some rows did not receive out-of-fold predictions."
    )

oof_predictions = (
    oof_probabilities >= 0.5
).astype(int)

print()
print("GROUPED CROSS-VALIDATION RESULTS")
print("--------------------------------")

print(
    "ROC-AUC:",
    round(roc_auc_score(y, oof_probabilities), 4)
)

print(
    "Precision:",
    round(
        precision_score(y, oof_predictions, zero_division=0),
        4
    )
)

print(
    "Recall:",
    round(
        recall_score(y, oof_predictions, zero_division=0),
        4
    )
)

print(
    "F1-score:",
    round(f1_score(y, oof_predictions, zero_division=0), 4)
)

print()
print("Confusion matrix (rows=true, columns=predicted)")
print("Class order: 0=Look-alike, 1=Oil")

print(
    confusion_matrix(
        y,
        oof_predictions,
        labels=[0, 1]
    )
)

print()
print("Classification report")

print(
    classification_report(
        y,
        oof_predictions,
        labels=[0, 1],
        target_names=["Look-alike", "Oil"],
        zero_division=0
    )
)

# --------------------------------------------------
# SAVE CROSS-VALIDATION RESULTS
# --------------------------------------------------

fold_df = pd.DataFrame(fold_rows)

fold_file = os.path.join(
    OUTPUT_DIR,
    "rf_grouped_cv_folds.csv"
)

fold_df.to_csv(fold_file, index=False)

prediction_df = df[["label"]].copy()

prediction_df["oof_probability_oil"] = oof_probabilities
prediction_df["oof_prediction"] = oof_predictions
prediction_df["image"] = df["image"]

if "phenomenon_class" in df.columns:
    prediction_df["phenomenon_class"] = df["phenomenon_class"]

prediction_file = os.path.join(
    OUTPUT_DIR,
    "rf_grouped_cv_predictions.csv"
)

prediction_df.to_csv(prediction_file, index=False)

print()
print("Saved fold metrics:", fold_file)
print("Saved out-of-fold predictions:", prediction_file)

# --------------------------------------------------
# TRAIN FINAL MODEL ON ALL AVAILABLE RECORDS
# --------------------------------------------------

print()
print("TRAINING FINAL RANDOM FOREST")
print("----------------------------")

final_model = RandomForestClassifier(
    n_estimators=400,
    class_weight="balanced",
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

final_model.fit(X, y)

# Save model and feature information together.
model_package = {
    "model": final_model,
    "features": FEATURES,
    "class_names": {
        0: "Look-alike",
        1: "Oil-like"
    },
    "probability_threshold": 0.5,
    "training_records": len(df),
    "model_type": "RandomForestClassifier"
}

joblib.dump(model_package, MODEL_FILE)

print("Final model saved:", MODEL_FILE)
print("Training records:", len(df))
print("Features:", len(FEATURES))
print("Model classes:", final_model.classes_)
print()
print("Training and evaluation workflow completed.")

