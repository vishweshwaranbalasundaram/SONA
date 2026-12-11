
"""
EXPERIMENT 18
Wireless Channel Quality Prediction
Random Forest vs XGBoost

Input: Wireless channel measurements
Output: Good / Moderate / Poor
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.dummy import DummyClassifier

from xgboost import XGBClassifier

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = "outputs/wireless_channel_engineered.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

print("=" * 65)
print("EXPERIMENT 18: WIRELESS CHANNEL QUALITY PREDICTION")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Shape:", df.shape)

# --------------------------------------------------
# 3. SELECT FEATURES AND TARGET
# --------------------------------------------------

# Use original measurements and engineered pilot phase.
# Exclude target-derived columns and redundant measurements.

feature_columns = [
    "snr_db",
    "pilot_gain_db",
    "pilot_phase_sin",
    "pilot_phase_cos",
]

target_column = "quality_label"

X = df[feature_columns].copy()
y = df[target_column].copy()

# Convert class names into numeric labels for XGBoost.
label_mapping = {
    "Good": 0,
    "Moderate": 1,
    "Poor": 2,
}

y = y.map(label_mapping)

if y.isna().any():
    raise ValueError("Unexpected or missing quality labels found.")

print("\nFeatures:")
print(feature_columns)

print("\nTarget classes:")
print(label_mapping)

print("\nClass distribution:")
print(df[target_column].value_counts())

# --------------------------------------------------
# 4. SPLIT DATASET
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 5. MAJORITY CLASS BASELINE
# --------------------------------------------------

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions,
)

print("\nMajority-class baseline accuracy:",
      f"{baseline_accuracy:.4f}")

# --------------------------------------------------
# 6. RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions,
)

print("\nRandom Forest Accuracy:",
      f"{rf_accuracy:.4f}")

print("\nRandom Forest Classification Report:")
print(
    classification_report(
        y_test,
        rf_predictions,
        labels=[0, 1, 2],
        target_names=["Good", "Moderate", "Poor"],
        zero_division=0,
    )
)

# --------------------------------------------------
# 7. XGBOOST
# --------------------------------------------------

print("\nTraining XGBoost...")

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    tree_method="hist",
)

xgb_model.fit(X_train, y_train)

xgb_predictions = xgb_model.predict(X_test)

xgb_accuracy = accuracy_score(
    y_test,
    xgb_predictions,
)

print("\nXGBoost Accuracy:",
      f"{xgb_accuracy:.4f}")

print("\nXGBoost Classification Report:")
print(
    classification_report(
        y_test,
        xgb_predictions,
        labels=[0, 1, 2],
        target_names=["Good", "Moderate", "Poor"],
        zero_division=0,
    )
)

# --------------------------------------------------
# 8. MODEL COMPARISON
# --------------------------------------------------

results = pd.DataFrame({
    "Model": [
        "Majority Baseline",
        "Random Forest",
        "XGBoost",
    ],
    "Accuracy": [
        baseline_accuracy,
        rf_accuracy,
        xgb_accuracy,
    ],
})

print("\nMODEL COMPARISON")
print(results.to_string(index=False))

# --------------------------------------------------
# 9. CONFUSION MATRICES
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, predictions, name in [
    (axes[0], rf_predictions, "Random Forest"),
    (axes[1], xgb_predictions, "XGBoost"),
]:
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2],
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Good", "Moderate", "Poor"],
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(name)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "wireless_confusion_matrices.png"),
    dpi=200,
)
plt.close()

# --------------------------------------------------
# 10. FEATURE IMPORTANCE
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, model, name in [
    (axes[0], rf_model, "Random Forest"),
    (axes[1], xgb_model, "XGBoost"),
]:
    importance = pd.Series(
        model.feature_importances_,
        index=feature_columns,
    ).sort_values()

    importance.plot(
        kind="barh",
        ax=ax,
    )

    ax.set_title(name)
    ax.set_xlabel("Feature Importance")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "wireless_feature_importance.png"),
    dpi=200,
)
plt.close()

# --------------------------------------------------
# 11. SAVE MODEL COMPARISON
# --------------------------------------------------

results.to_csv(
    os.path.join(OUTPUT_DIR, "wireless_model_comparison.csv"),
    index=False,
)

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\nGENERATED FILES")
print("- outputs/wireless_confusion_matrices.png")
print("- outputs/wireless_feature_importance.png")
print("- outputs/wireless_model_comparison.csv")

print("\nEXPERIMENT 18 COMPLETED!")
print("=" * 65)
