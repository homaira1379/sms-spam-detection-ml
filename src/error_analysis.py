from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Project directories
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Load validation data
df = pd.read_csv(DATA_DIR / "validation.csv")
X_val = load_npz(DATA_DIR / "X_validation.npz")

# Load trained models
baseline = joblib.load(MODEL_DIR / "linear_svm.joblib")
tuned = joblib.load(MODEL_DIR / "tuned_linear_svm.joblib")

# Support checkpoints containing a model dictionary
if isinstance(baseline, dict):
    baseline = baseline["model"]

if isinstance(tuned, dict):
    tuned = tuned["model"]

# Convert labels into numeric values
def encode_labels(labels):
    return pd.Series(labels).replace(
        {"ham": 0, "spam": 1}
    ).astype(int).to_numpy()

y_val = encode_labels(df["label"])

# Generate predictions
baseline_pred = encode_labels(baseline.predict(X_val))
tuned_pred = encode_labels(tuned.predict(X_val))

assert len(df) == X_val.shape[0]

# Store actual and predicted labels
df["actual"] = y_val
df["baseline_prediction"] = baseline_pred
df["tuned_prediction"] = tuned_pred

print("=== VALIDATION ERROR ANALYSIS ===")
print("Total validation messages:", len(df))

# Compare both models
for name, predictions in [
    ("Baseline SVM", baseline_pred),
    ("Tuned SVM", tuned_pred)
]:
    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    print(f"\n=== {name} ===")
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)

    print(classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Ham", "Spam"],
        digits=4,
        zero_division=0
    ))

# Identify incorrectly classified messages
false_positives = df[
    (df["actual"] == 0) &
    (df["tuned_prediction"] == 1)
]

false_negatives = df[
    (df["actual"] == 1) &
    (df["tuned_prediction"] == 0)
]

errors = df[df["actual"] != df["tuned_prediction"]].copy()

errors["error_type"] = errors["actual"].map({
    0: "False Positive",
    1: "False Negative"
})

print("\n=== TUNED MODEL ERRORS ===")
print("Total errors:", len(errors))
print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))

# Display examples for manual investigation
print("\n=== FALSE POSITIVE EXAMPLES ===")

for message in false_positives["message"].head(5):
    print("-", message)

print("\n=== FALSE NEGATIVE EXAMPLES ===")

for message in false_negatives["message"].head(5):
    print("-", message)

# Identify errors corrected through tuning
corrected = df[
    (df["baseline_prediction"] != df["actual"]) &
    (df["tuned_prediction"] == df["actual"])
]

new_errors = df[
    (df["baseline_prediction"] == df["actual"]) &
    (df["tuned_prediction"] != df["actual"])
]

print("\n=== EFFECT OF HYPERPARAMETER TUNING ===")
print("Previous errors corrected:", len(corrected))
print("New errors introduced:", len(new_errors))

# Save error analysis results
errors.to_csv(
    RESULTS_DIR / "validation_errors.csv",
    index=False
)

corrected.to_csv(
    RESULTS_DIR / "corrected_predictions.csv",
    index=False
)

# Generate confusion matrix comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, name, predictions in [
    (axes[0], "Baseline Linear SVM", baseline_pred),
    (axes[1], "Tuned Linear SVM", tuned_pred)
]:
    cm = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Ham", "Spam"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "validation_confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nError analysis results saved successfully.")
print("Error analysis completed successfully.")