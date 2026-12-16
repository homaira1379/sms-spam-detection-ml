
from pathlib import Path
import time

import pandas as pd
import joblib
from scipy.sparse import load_npz

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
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

MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42

# Load TF-IDF features
X_train = load_npz(DATA / "X_train.npz")
X_val = load_npz(DATA / "X_validation.npz")

# Load and encode labels
y_train = pd.read_csv(DATA / "train.csv")["label"].map(
    {"ham": 0, "spam": 1}
)

y_val = pd.read_csv(DATA / "validation.csv")["label"].map(
    {"ham": 0, "spam": 1}
)

# Check that features and labels match
assert X_train.shape[0] == len(y_train)
assert X_val.shape[0] == len(y_val)
assert not y_train.isna().any()
assert not y_val.isna().any()

# Define three classification models
models = {
    "Naive Bayes": MultinomialNB(alpha=1.0),

    "Logistic Regression": LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        random_state=RANDOM_STATE
    )
}

results = []

print("=== MODEL TRAINING AND COMPARISON ===")
print("Training samples:", X_train.shape[0])
print("Validation samples:", X_val.shape[0])
print("Number of features:", X_train.shape[1])

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Measure training time
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    # Generate predictions
    predictions = model.predict(X_val)
    train_predictions = model.predict(X_train)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(y_val, predictions, zero_division=0)
    train_f1 = f1_score(y_train, train_predictions)

    # Save the trained model
    filename = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(model, MODELS / filename)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Validation_F1": f1,
        "Training_F1": train_f1,
        "Training_Time_Seconds": training_time,
        "Checkpoint": filename
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Validation F1: {f1:.4f}")
    print(f"Training F1: {train_f1:.4f}")
    print(f"Training time: {training_time:.4f} seconds")
    print(f"Checkpoint: {filename}")

# Rank models using validation F1-score
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "Validation_F1", ascending=False
)

results_df.to_csv(
    RESULTS / "model_comparison.csv",
    index=False
)

print("\n=== FINAL MODEL COMPARISON ===")
print(results_df.to_string(index=False))

print("\nBest baseline model:", results_df.iloc[0]["Model"])
print("Model training completed successfully.")
