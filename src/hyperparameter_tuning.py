
from pathlib import Path
import time

import pandas as pd
import joblib
from scipy.sparse import load_npz

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Project directories
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

RANDOM_STATE = 42

# Load training and validation features
X_train = load_npz(DATA / "X_train.npz")
X_val = load_npz(DATA / "X_validation.npz")

# Load and encode labels
y_train = pd.read_csv(DATA / "train.csv")["label"].map(
    {"ham": 0, "spam": 1}
)

y_val = pd.read_csv(DATA / "validation.csv")["label"].map(
    {"ham": 0, "spam": 1}
)

assert X_train.shape[0] == len(y_train)
assert X_val.shape[0] == len(y_val)
assert not y_train.isna().any()
assert not y_val.isna().any()

# Regularization values to investigate
c_values = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

results = []
best_f1 = -1.0
best_model = None
best_c = None

print("=== LINEAR SVM HYPERPARAMETER TUNING ===")

for c in c_values:

    model = LinearSVC(
        C=c,
        random_state=RANDOM_STATE
    )

    # Measure training time
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    # Generate predictions
    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    # Calculate performance metrics
    train_f1 = f1_score(y_train, train_predictions)
    val_f1 = f1_score(y_val, val_predictions)

    accuracy = accuracy_score(y_val, val_predictions)
    precision = precision_score(
        y_val, val_predictions, zero_division=0
    )
    recall = recall_score(
        y_val, val_predictions, zero_division=0
    )

    gap = train_f1 - val_f1

    results.append({
        "C": c,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Training_F1": train_f1,
        "Validation_F1": val_f1,
        "F1_Gap": gap,
        "Training_Time_Seconds": training_time
    })

    print(f"\nC = {c}")
    print(f"Training F1: {train_f1:.4f}")
    print(f"Validation F1: {val_f1:.4f}")
    print(f"F1 gap: {gap:.4f}")
    print(f"Training time: {training_time:.4f} seconds")

    # Select the best model using validation F1
    if val_f1 > best_f1:
        best_f1 = val_f1
        best_model = model
        best_c = c

# Save experiment results
results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS / "hyperparameter_tuning.csv",
    index=False
)

# Save the best model separately
checkpoint = MODELS / "tuned_linear_svm.joblib"
joblib.dump(best_model, checkpoint)

print("\n=== HYPERPARAMETER COMPARISON ===")
print(results_df.round(4).to_string(index=False))

print("\n=== BEST MODEL ===")
print("Best C:", best_c)
print(f"Best validation F1: {best_f1:.4f}")
print("Checkpoint:", checkpoint.name)
print("Hyperparameter tuning completed successfully.")
