from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load experimental results
baseline = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
tuning = pd.read_csv(RESULTS_DIR / "hyperparameter_tuning.csv")
final_test = pd.read_csv(RESULTS_DIR / "final_test_metrics.csv")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "white"
})


def save_figure(fig, filename):
    """Save a high-resolution figure."""
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Saved: {filename}")


def add_bar_labels(ax):
    """Display metric values above bars."""
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )


# 1. Baseline model performance comparison
comparison = baseline.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "Validation_F1"]
].rename(columns={"Validation_F1": "F1 Score"})

ax = comparison.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.75
)

ax.set_title("Baseline Model Performance Comparison")
ax.set_xlabel("Machine Learning Model")
ax.set_ylabel("Validation Score")
ax.set_ylim(0, 1.15)
ax.tick_params(axis="x", rotation=0)
ax.legend(loc="upper center", ncol=4)
ax.grid(axis="y", alpha=0.25)

add_bar_labels(ax)

save_figure(
    ax.get_figure(),
    "01_model_performance_comparison.png"
)


# 2. Hyperparameter tuning
tuning = tuning.sort_values("C")

best_index = tuning["Validation_F1"].idxmax()
best_row = tuning.loc[best_index]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    tuning["C"],
    tuning["Validation_F1"],
    marker="o",
    linewidth=2,
    label="Validation F1"
)

ax.scatter(
    best_row["C"],
    best_row["Validation_F1"],
    s=120,
    marker="*",
    zorder=5,
    label=f"Best C = {best_row['C']}"
)

ax.set_xscale("log")
ax.set_title("Effect of C on Linear SVM Performance")
ax.set_xlabel("Regularization Parameter (C)")
ax.set_ylabel("Validation F1 Score")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend()

save_figure(
    fig,
    "02_hyperparameter_tuning.png"
)


# 3. Training versus validation F1
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    tuning["C"],
    tuning["Training_F1"],
    marker="o",
    linewidth=2,
    label="Training F1"
)

ax.plot(
    tuning["C"],
    tuning["Validation_F1"],
    marker="s",
    linewidth=2,
    label="Validation F1"
)

ax.set_xscale("log")
ax.set_title("Training vs. Validation F1 Score")
ax.set_xlabel("Regularization Parameter (C)")
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend()

save_figure(
    fig,
    "03_training_vs_validation_f1.png"
)


# 4. Baseline versus tuned Linear SVM
baseline_svm = baseline.loc[
    baseline["Model"] == "Linear SVM"
].iloc[0]

svm_comparison = pd.DataFrame({
    "Baseline SVM": [
        baseline_svm["Accuracy"],
        baseline_svm["Precision"],
        baseline_svm["Recall"],
        baseline_svm["Validation_F1"]
    ],
    "Tuned SVM": [
        best_row["Accuracy"],
        best_row["Precision"],
        best_row["Recall"],
        best_row["Validation_F1"]
    ]
}, index=[
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
])

ax = svm_comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Baseline vs. Tuned Linear SVM")
ax.set_xlabel("Evaluation Metric")
ax.set_ylabel("Validation Score")
ax.set_ylim(0, 1.15)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.25)
ax.legend()

add_bar_labels(ax)

save_figure(
    ax.get_figure(),
    "04_baseline_vs_tuned_svm.png"
)


# 5. Final test performance
test_row = final_test.iloc[0]

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

scores = [
    test_row["Accuracy"],
    test_row["Precision"],
    test_row["Recall"],
    test_row["F1_Score"]
]

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(metrics, scores, width=0.55)

ax.set_title("Final Test Performance - Tuned Linear SVM")
ax.set_ylabel("Test Score")
ax.set_ylim(0, 1.10)
ax.grid(axis="y", alpha=0.25)

add_bar_labels(ax)

save_figure(
    fig,
    "05_final_test_performance.png"
)


print("\nAll five visualizations saved successfully.")
print(f"Output directory: {FIGURES_DIR}")
print("Results visualization completed successfully.")