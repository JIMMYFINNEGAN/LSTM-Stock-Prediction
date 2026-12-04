
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


# 1. LSTM training and validation loss

history = pd.read_csv(
    BASE_DIR / "results" / "training_history.csv"
)

best_epoch = history.loc[history["val_loss"].idxmin(), "epoch"]

plt.figure(figsize=(9, 5))
plt.plot(history["epoch"], history["train_loss"],
         marker="o", label="Training")
plt.plot(history["epoch"], history["val_loss"],
         marker="o", label="Validation")
plt.axvline(best_epoch, linestyle="--",
            color="gray", label="Best epoch")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("LSTM Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
save_figure("lstm_loss.png")


# 2. LSTM training and validation accuracy

plt.figure(figsize=(9, 5))
plt.plot(history["epoch"], history["train_accuracy"] * 100,
         marker="o", label="Training")
plt.plot(history["epoch"], history["val_accuracy"] * 100,
         marker="o", label="Validation")
plt.axhline(52.46, linestyle="--",
            color="gray", label="Validation baseline")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("LSTM Training and Validation Accuracy")
plt.legend()
plt.grid(alpha=0.3)
save_figure("lstm_accuracy.png")


# 3. Chronos training and validation loss

with open(
    BASE_DIR / "results_chronos" /
    "checkpoint-1700" / "trainer_state.json"
) as file:
    trainer_state = json.load(file)

logs = pd.DataFrame(trainer_state["log_history"])

training = logs.dropna(subset=["loss"])
validation = logs.dropna(subset=["eval_loss"])

plt.figure(figsize=(9, 5))
plt.plot(training["step"], training["loss"],
         alpha=0.5, label="Training")
plt.plot(validation["step"], validation["eval_loss"],
         marker="o", label="Validation")
plt.xlabel("Optimization Step")
plt.ylabel("Quantile Loss")
plt.title("Chronos Fine-Tuning Loss Through Best Checkpoint")
plt.legend()
plt.grid(alpha=0.3)
save_figure("chronos_loss.png")


# Load final test predictions

results = np.load(
    BASE_DIR / "results" / "test_predictions.npz"
)

actual = results["actual"]

lstm_predictions = results["lstm_predictions"]
chronos_predictions = results["chronos_predictions"]

lstm_scores = results["lstm_scores"]
chronos_scores = results["chronos_scores"]

baseline_predictions = np.zeros_like(actual)
baseline_scores = np.zeros(len(actual))


# 4. Final test metric comparison

models = {
    "Baseline": (baseline_predictions, baseline_scores),
    "LSTM": (lstm_predictions, lstm_scores),
    "Chronos": (chronos_predictions, chronos_scores)
}

metrics = {}

for name, (predictions, scores) in models.items():
    metrics[name] = [
        accuracy_score(actual, predictions),
        balanced_accuracy_score(actual, predictions),
        f1_score(actual, predictions, zero_division=0),
        roc_auc_score(actual, scores)
    ]

metrics_df = pd.DataFrame(
    metrics,
    index=["Accuracy", "Balanced Accuracy", "F1", "ROC-AUC"]
)

metrics_df.plot(kind="bar", figsize=(10, 6))
plt.ylabel("Score")
plt.title("Final Test Performance Comparison")
plt.xticks(rotation=0)
plt.ylim(0, 0.65)
plt.legend()
plt.grid(axis="y", alpha=0.3)
save_figure("test_metrics.png")


# 5. Confusion matrices

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, name, predictions in [
    (axes[0], "LSTM", lstm_predictions),
    (axes[1], "Chronos", chronos_predictions)
]:
    matrix = confusion_matrix(actual, predictions, labels=[0, 1])

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Down/Flat", "Up"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format=",d"
    )

    ax.set_title(name)

fig.suptitle("Test Set Confusion Matrices")
save_figure("confusion_matrices.png")


# 6. ROC curves

plt.figure(figsize=(7, 6))

for name, scores in [
    ("LSTM", lstm_scores),
    ("Chronos", chronos_scores)
]:
    fpr, tpr, _ = roc_curve(actual, scores)
    auc = roc_auc_score(actual, scores)

    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--",
         color="gray", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
save_figure("roc_curves.png")


# 7. Model parameter comparison

names = ["LSTM", "Chronos"]
total_parameters = [3252, 27934624 + 411264]
trainable_parameters = [3252, 411264]

x = np.arange(len(names))
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(x - width / 2, total_parameters,
        width, label="Total parameters")
plt.bar(x + width / 2, trainable_parameters,
        width, label="Trainable parameters")

plt.xticks(x, names)
plt.yscale("log")
plt.ylabel("Parameters (Log Scale)")
plt.title("Model Parameter Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
save_figure("parameter_comparison.png")


# 8. Inference time comparison

times = [8.36, 1768.64]

plt.figure(figsize=(8, 5))
bars = plt.bar(names, times)

for bar, value in zip(bars, times):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value * 1.1,
        f"{value:,.2f} s",
        ha="center"
    )

plt.yscale("log")
plt.ylim(1, 5000)
plt.ylabel("Seconds (Log Scale)")
plt.title("Measured Inference Time Comparison")
plt.grid(axis="y", alpha=0.3)
save_figure("inference_time.png")


# Save final evaluation metrics

metrics_df = metrics_df.T
metrics_df.to_csv(BASE_DIR / "results" / "test_metrics.csv")

print("\nFINAL TEST METRICS")
print(metrics_df.round(4))

print("\nAll figures saved successfully.")
