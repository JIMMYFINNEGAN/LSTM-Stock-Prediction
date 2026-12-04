
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from chronos import Chronos2Pipeline
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from dataset import build_datasets, FEATURE_COLUMNS
from model import StockLSTM

BASE_DIR = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 256


def print_metrics(name, actual, predicted, scores, elapsed):
    print(f"\n{name} RESULTS")
    print("=" * 50)
    print(f"Accuracy:          {accuracy_score(actual, predicted):.4%}")
    print(f"Balanced accuracy: {balanced_accuracy_score(actual, predicted):.4%}")
    print(f"Precision:         {precision_score(actual, predicted, zero_division=0):.4f}")
    print(f"Recall:            {recall_score(actual, predicted, zero_division=0):.4f}")
    print(f"F1 score:          {f1_score(actual, predicted, zero_division=0):.4f}")
    print(f"ROC-AUC:           {roc_auc_score(actual, scores):.4f}")
    print(f"Inference time:    {elapsed:.2f} seconds")
    print("Confusion matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--samples", type=int, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    _, val_data, test_data = build_datasets()

    dataset = val_data if args.benchmark else test_data
    sample_size = 10000 if args.benchmark else args.samples

    if sample_size is not None:
        rng = np.random.default_rng(SEED)
        indices = rng.choice(
            len(dataset),
            size=min(sample_size, len(dataset)),
            replace=False
        )
    else:
        indices = np.arange(len(dataset))

    print("Dataset:", "Validation" if args.benchmark else "Test")
    print(f"Evaluation examples: {len(indices):,}")

    normalization = np.load(BASE_DIR / "normalization.npz")
    zero_threshold = (
        -normalization["mean"][0] / normalization["std"][0]
    )

    lstm = StockLSTM().to(device)
    lstm.load_state_dict(
        torch.load(
            BASE_DIR / "results" / "best_model.pt",
            map_location=device,
            weights_only=True
        )
    )
    lstm.eval()

    print("LSTM weights loaded successfully.")

    chronos = Chronos2Pipeline.from_pretrained(
        "autogluon/chronos-2-small",
        device_map=device
    )

    chronos.model = PeftModel.from_pretrained(
        chronos.model,
        BASE_DIR / "results_chronos" / "finetuned-ckpt"
    )
    chronos.model.eval()

    print("Chronos adapter loaded successfully.")

    actual = []
    lstm_scores = []
    chronos_scores = []

    lstm_time = 0
    chronos_time = 0

    for start in range(0, len(indices), BATCH_SIZE):
        batch_indices = indices[start:start + BATCH_SIZE]

        examples = [dataset[int(i)] for i in batch_indices]

        X = torch.stack([example[0] for example in examples])
        y = torch.stack([example[1] for example in examples])

        actual.extend(y.numpy())

        start_time = time.perf_counter()

        with torch.inference_mode():
            logits = lstm(X.to(device))
            probabilities = torch.softmax(logits, dim=1)[:, 1]
            lstm_scores.extend(probabilities.cpu().numpy())

        lstm_time += time.perf_counter() - start_time

        start_time = time.perf_counter()

        inputs = []

        for features in X.numpy():
            inputs.append({
                "target": features[:, 0].copy(),
                "past_covariates": {
                    name: features[:, i].copy()
                    for i, name in enumerate(FEATURE_COLUMNS)
                    if i != 0
                }
            })

        with torch.inference_mode():
            quantiles, _ = chronos.predict_quantiles(
                inputs,
                prediction_length=1,
                quantile_levels=[0.5],
                batch_size=BATCH_SIZE
            )

        for forecast in quantiles:
            chronos_scores.append(forecast.reshape(-1)[0].item())

        chronos_time += time.perf_counter() - start_time

        completed = min(start + BATCH_SIZE, len(indices))

        if completed % (BATCH_SIZE * 20) == 0 or completed == len(indices):
            print(f"Evaluated {completed:,} / {len(indices):,}")

    actual = np.asarray(actual)
    lstm_scores = np.asarray(lstm_scores)
    chronos_scores = np.asarray(chronos_scores)

    lstm_predictions = (lstm_scores > 0.5).astype(int)
    chronos_predictions = (
        chronos_scores > zero_threshold
    ).astype(int)

    print(f"\nMajority baseline: {np.mean(actual == 0):.4%}")

    print_metrics(
        "LSTM",
        actual,
        lstm_predictions,
        lstm_scores,
        lstm_time
    )

    print_metrics(
        "CHRONOS",
        actual,
        chronos_predictions,
        chronos_scores,
        chronos_time
    )

    if args.benchmark:
        estimated_hours = (
            chronos_time / len(indices) * len(test_data) / 3600
        )

        print(
            f"\nEstimated full Chronos test time: "
            f"{estimated_hours:.2f} hours"
        )
    else:
        np.savez(
            BASE_DIR / "results" / "test_predictions.npz",
            indices=indices,
            actual=actual,
            lstm_scores=lstm_scores,
            lstm_predictions=lstm_predictions,
            chronos_scores=chronos_scores,
            chronos_predictions=chronos_predictions
        )

        print("\nTest predictions saved successfully.")


if __name__ == "__main__":
    main()
