
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Subset

from dataset import build_datasets, create_dataloaders
from model import StockLSTM

RESULTS_DIR = Path(__file__).resolve().parent / "results"

SEED = 42
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
MAX_EPOCHS = 20
PATIENCE = 3
NOISE_STD = 0.01


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for X, y in loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if training:
                # Training-only data augmentation
                X = X + torch.randn_like(X) * NOISE_STD
                optimizer.zero_grad()

            outputs = model(X)
            loss = criterion(outputs, y)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (outputs.argmax(dim=1) == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    set_seed()
    RESULTS_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Batch size:", args.batch_size)

    # Load datasets
    start = time.perf_counter()
    train_data, val_data, test_data = build_datasets()
    print(f"Dataset loading time: {time.perf_counter() - start:.2f}s")

    full_train_size = len(train_data)
    full_val_size = len(val_data)

    # Use smaller subsets for benchmarking
    if args.benchmark:
        rng = np.random.default_rng(SEED)

        train_indices = rng.choice(
            full_train_size, min(100_000, full_train_size), replace=False
        )

        val_indices = rng.choice(
            full_val_size, min(100_000, full_val_size), replace=False
        )

        train_data = Subset(train_data, train_indices.tolist())
        val_data = Subset(val_data, val_indices.tolist())
        args.epochs = 1

    train_loader, val_loader, _ = create_dataloaders(
        train_data, val_data, test_data,
        batch_size=args.batch_size,
        num_workers=args.workers
    )

    # Model and training configuration
    model = StockLSTM().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, weight_decay=0.0001)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    best_val_loss = float("inf")
    no_improvement = 0
    history = []

    # Training loop
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        train_time = time.perf_counter() - start

        start = time.perf_counter()
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device
        )
        val_time = time.perf_counter() - start

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Train loss: {train_loss:.6f} | Accuracy: {train_acc:.2%}")
        print(f"Val loss:   {val_loss:.6f} | Accuracy: {val_acc:.2%}")
        print(f"Epoch time: {(train_time + val_time) / 60:.2f} minutes")
        print(f"Learning rate: {lr:.6f}", flush=True)

        # Estimate full training time
        if args.benchmark:
            estimated_train = train_time * full_train_size / len(train_data)
            estimated_val = val_time * full_val_size / len(val_data)
            estimated_epoch = estimated_train + estimated_val

            print("\nBENCHMARK RESULTS")
            print(f"Training speed: {len(train_data) / train_time:,.0f} sequences/sec")
            print(f"Validation speed: {len(val_data) / val_time:,.0f} sequences/sec")
            print(f"Estimated full epoch: {estimated_epoch / 60:.2f} minutes")
            print(f"Estimated 10 epochs: {estimated_epoch * 10 / 3600:.2f} hours")
            print(f"Estimated 20 epochs: {estimated_epoch * 20 / 3600:.2f} hours")
            return

        scheduler.step(val_loss)

        # Save training history
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "learning_rate": lr,
            "epoch_seconds": train_time + val_time
        })

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_history.csv", index=False
        )

        # Save best model and check early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improvement = 0
            torch.save(model.state_dict(), RESULTS_DIR / "best_model.pt")
            print("Best model saved.")
        else:
            no_improvement += 1

        if no_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Epochs completed: {len(history)}")
    print(f"Total training time: {sum(h['epoch_seconds'] for h in history) / 3600:.2f} hours")


if __name__ == "__main__":
    main()
