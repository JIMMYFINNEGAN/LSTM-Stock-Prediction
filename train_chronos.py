import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from chronos import Chronos2Pipeline
from transformers import EarlyStoppingCallback

from dataset import build_datasets, FEATURE_COLUMNS, LOOKBACK

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results_chronos"

MODEL_NAME = "autogluon/chronos-2-small"

SEED = 42
TRAIN_SAMPLES = 100_000_000
VAL_SAMPLES = 10_000
BATCH_SIZE = 256
LEARNING_RATE = 0.00001
NUM_STEPS = 10000


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def prepare_chronos_inputs(dataset, sample_size):
    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(dataset),
        size=min(sample_size, len(dataset)),
        replace=False
    )

    inputs = []

    for index in indices:
        stock_id, end = dataset.indices[index]
        start = end - LOOKBACK + 1

        # Historical input and next-day forecasting target
        features = dataset.stock_features[stock_id][
            start:end + 2
        ].copy()

        if not np.isfinite(features[:, 0]).all():
            continue

        # Hide all future covariates
        features[-1, 1:] = np.nan

        inputs.append({
            "target": features[:, 0].copy(),
            "past_covariates": {
                name: features[:, i].copy()
                for i, name in enumerate(FEATURE_COLUMNS)
                if i != 0
            }
        })

    return inputs


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-samples", type=int, default=TRAIN_SAMPLES
    )
    parser.add_argument(
        "--val-samples", type=int, default=VAL_SAMPLES
    )
    parser.add_argument(
        "--steps", type=int, default=NUM_STEPS
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE
    )
    parser.add_argument(
        "--benchmark", action="store_true"
    )

    args = parser.parse_args()

    set_seed()

    if args.benchmark:
        args.train_samples = 1000
        args.val_samples = 100
        args.steps = 20

    output_dir = (
        BASE_DIR / "results_chronos_benchmark"
        if args.benchmark else RESULTS_DIR
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Load existing datasets
    train_data, val_data, _ = build_datasets()

    # Prepare Chronos inputs
    print("\nPreparing Chronos training inputs...")

    train_inputs = prepare_chronos_inputs(
        train_data, args.train_samples
    )

    val_inputs = prepare_chronos_inputs(
        val_data, args.val_samples
    )

    print("Training examples:", len(train_inputs))
    print("Validation examples:", len(val_inputs))

    # Load pretrained model
    pipeline = Chronos2Pipeline.from_pretrained(
        MODEL_NAME,
        device_map=device
    )

    total_params = sum(
        p.numel() for p in pipeline.model.parameters()
    )

    print(f"Pretrained parameters: {total_params:,}")

    # Fine-tune using LoRA
    print("\nStarting Chronos fine-tuning...")

    start = time.perf_counter()

    finetuned_pipeline = pipeline.fit(
        inputs=train_inputs,
        validation_inputs=val_inputs,
        prediction_length=1,
        context_length=LOOKBACK,
        min_past=LOOKBACK,
        finetune_mode="lora",
        learning_rate=LEARNING_RATE,
        num_steps=args.steps,
        batch_size=args.batch_size,
        output_dir=output_dir,
        logging_steps=10,
        eval_steps=10 if args.benchmark else 100,
        save_steps=10 if args.benchmark else 100,
        seed=SEED,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=3
            )
        ]
    )

    elapsed = time.perf_counter() - start

    trainable_params = sum(
        p.numel()
        for p in finetuned_pipeline.model.parameters()
        if p.requires_grad
    )

    print("\nTRAINING COMPLETE")
    print(f"Training time: {elapsed / 60:.2f} minutes")
    print(f"Trainable parameters: {trainable_params:,}")
    print("Model saved to:", output_dir / "finetuned-ckpt")


if __name__ == "__main__":
    main()