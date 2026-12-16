
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Load the unseen test dataset
test_df = pd.read_csv(DATA_DIR / "test.csv")

# Load the saved vectorizer and trained model
vectorizer = joblib.load(
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

model = joblib.load(
    MODELS_DIR / "tuned_linear_svm.joblib"
)

# Transform test messages without fitting the vectorizer again
X_test = vectorizer.transform(test_df["message"])

# Match the label format used during model training
if set(model.classes_) == {0, 1}:
    y_test = test_df["label"].map({"ham": 0, "spam": 1})
    labels = [0, 1]
    positive_label = 1
else:
    y_test = test_df["label"]
    labels = ["ham", "spam"]
    positive_label = "spam"

# Generate predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label=positive_label
)

recall = recall_score(
    y_test, y_pred, pos_label=positive_label
)

f1 = f1_score(
    y_test, y_pred, pos_label=positive_label
)

# Display final evaluation results
print("=== FINAL TEST EVALUATION ===")
print("Model: Tuned Linear SVM")
print("Selected C:", model.C)
print("Test samples:", len(test_df))
print("Test matrix shape:", X_test.shape)

print("\n=== PERFORMANCE METRICS ===")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# Generate classification report
print("\n=== CLASSIFICATION REPORT ===")

print(classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=["Ham", "Spam"],
    digits=4
))

# Calculate confusion matrix
cm = confusion_matrix(
    y_test, y_pred, labels=labels
)

tn, fp, fn, tp = cm.ravel()

print("\n=== CONFUSION MATRIX ===")
print(cm)

print("\nTrue negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)
print("Total errors:", fp + fn)

# Save final performance metrics
metrics = pd.DataFrame([{
    "Model": "Tuned Linear SVM",
    "C": model.C,
    "Test_Samples": len(test_df),
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "True_Negatives": tn,
    "False_Positives": fp,
    "False_Negatives": fn,
    "True_Positives": tp
}])

metrics.to_csv(
    RESULTS_DIR / "final_test_metrics.csv",
    index=False
)

# Save individual test predictions
predictions = test_df.copy()
predictions["predicted_label"] = y_pred
predictions["correct_prediction"] = (
    y_test.to_numpy() == y_pred
)

if positive_label == 1:
    predictions["predicted_label"] = (
        predictions["predicted_label"]
        .map({0: "ham", 1: "spam"})
    )

predictions.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

# Save incorrectly classified messages
errors = predictions[
    ~predictions["correct_prediction"]
]

errors.to_csv(
    RESULTS_DIR / "test_errors.csv",
    index=False
)

# Generate and save confusion matrix visualization
fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title("Final Test Confusion Matrix - Tuned Linear SVM")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "test_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nFinal test results saved successfully.")
print("Final model evaluation completed successfully.")
