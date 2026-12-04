
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import torch

from torch.utils.data import Dataset, DataLoader

BASE_DIR = Path(__file__).resolve().parent
PREPARED_DIR = BASE_DIR / "prepared_data"

LOOKBACK = 60
VOLUME_WINDOW = 20
BATCH_SIZE = 1024
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

LOWER_PERCENTILE = 0.001
UPPER_PERCENTILE = 0.999

FEATURE_COLUMNS = [
    "Daily_Return",
    "Opening_Gap",
    "Intraday_Return",
    "Daily_Range",
    "Relative_Volume"
]


class StockDataset(Dataset):

    def __init__(self, stock_features, stock_targets, indices):

        self.stock_features = stock_features
        self.stock_targets = stock_targets
        self.indices = indices

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        stock_id, end = self.indices[index]

        start = end - LOOKBACK + 1

        # Retrieve the 60-day feature sequence
        X = self.stock_features[stock_id][start:end + 1]

        # Retrieve the next-day classification target
        y = self.stock_targets[stock_id][end]

        return (
            torch.from_numpy(X),
            torch.tensor(y, dtype=torch.long)
        )


def build_datasets():

    csv_files = sorted(PREPARED_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No prepared stock files found.")

    # Create a calendar of valid trading days
    calendar = mcal.get_calendar("NYSE")

    trading_days = calendar.valid_days(
        start_date="2000-01-01",
        end_date="2020-04-01"
    ).tz_localize(None)

    # Establish chronological split boundaries
    train_end = trading_days[
        int(len(trading_days) * TRAIN_RATIO) - 1
    ]

    val_end = trading_days[
        int(len(trading_days) * (TRAIN_RATIO + VAL_RATIO)) - 1
    ]

    print("DATE SPLITS")
    print(f"Training ends:   {train_end.date()}")
    print(f"Validation ends: {val_end.date()}")
    print(f"Testing ends:    {trading_days[-1].date()}")

    stock_features = []
    stock_targets = []

    train_indices = []
    val_indices = []
    test_indices = []

    training_feature_rows = []

    rejected_sequences = 0

    print(f"\nLoading {len(csv_files):,} stock files...\n")

    for i, file in enumerate(csv_files, start=1):

        df = pd.read_csv(
            file,
            parse_dates=["Date", "Target_Date"]
        )

        df = df.sort_values("Date").reset_index(drop=True)

        dates = pd.DatetimeIndex(df["Date"])
        target_dates = df["Target_Date"]

        features = df[FEATURE_COLUMNS].to_numpy(
            dtype=np.float32
        )

        targets = df["Target"].fillna(-1).to_numpy(
            dtype=np.int8
        )

        # Map observations to trading calendar positions
        session_positions = trading_days.get_indexer(dates)

        # Identify missing or invalid trading days
        bad_steps = np.ones(len(df), dtype=np.int32)

        bad_steps[1:] = (
            (np.diff(session_positions) != 1)
            | (session_positions[1:] < 0)
            | (session_positions[:-1] < 0)
        )

        # Prefix sums for efficient continuity checks
        cumulative_bad = np.cumsum(bad_steps)

        # Find potential sequence endpoints
        endpoints = np.flatnonzero(
            df["Sequence_Valid"].to_numpy() == 1
        )

        original_count = len(endpoints)

        # Include the additional 20 days for relative volume
        history_start = (
            endpoints - LOOKBACK + 1 - VOLUME_WINDOW
        )

        valid_bounds = (
            (history_start >= 0)
            & (endpoints + 1 < len(df))
        )

        endpoints = endpoints[valid_bounds]
        history_start = history_start[valid_bounds]

        # Verify continuity through the target day
        continuous = (
            cumulative_bad[endpoints + 1]
            - cumulative_bad[history_start]
        ) == 0

        endpoints = endpoints[continuous]

        rejected_sequences += original_count - len(endpoints)

        if len(endpoints) == 0:
            continue

        stock_id = len(stock_features)

        stock_features.append(features)
        stock_targets.append(targets)

        # Assign sequences according to target dates
        sequence_dates = target_dates.iloc[endpoints]

        train_mask = (
            sequence_dates <= train_end
        ).to_numpy()

        val_mask = (
            (sequence_dates > train_end)
            & (sequence_dates <= val_end)
        ).to_numpy()

        test_mask = (
            (sequence_dates > val_end)
            & (sequence_dates <= trading_days[-1])
        ).to_numpy()

        train_ends = endpoints[train_mask]
        val_ends = endpoints[val_mask]
        test_ends = endpoints[test_mask]

        # Store stock IDs and sequence endpoints
        for split_indices, split_ends in [
            (train_indices, train_ends),
            (val_indices, val_ends),
            (test_indices, test_ends)
        ]:

            if len(split_ends) > 0:

                pairs = np.column_stack((
                    np.full(
                        len(split_ends),
                        stock_id,
                        dtype=np.int32
                    ),
                    split_ends.astype(np.int32)
                ))

                split_indices.append(pairs)

        # Collect unique feature rows used in training
        if len(train_ends) > 0:

            coverage = np.zeros(
                len(df) + 1, dtype=np.int32
            )

            np.add.at(
                coverage,
                train_ends - LOOKBACK + 1,
                1
            )

            np.add.at(
                coverage,
                train_ends + 1,
                -1
            )

            training_rows = np.cumsum(coverage[:-1]) > 0

            training_features = features[training_rows]

            training_feature_rows.append(training_features)

        if i % 500 == 0:

            print(f"Processed {i:,} / {len(csv_files):,} files")

    if not training_feature_rows:
        raise ValueError("No valid training data found.")

    # Combine unique training feature observations
    training_data = np.concatenate(
        training_feature_rows, axis=0
    )

    training_feature_rows.clear()

    # Calculate clipping thresholds using only training data
    lower = np.quantile(
        training_data, LOWER_PERCENTILE, axis=0
    ).astype(np.float32)

    upper = np.quantile(
        training_data, UPPER_PERCENTILE, axis=0
    ).astype(np.float32)

    print("\nCLIPPING THRESHOLDS")

    for name, low, high in zip(
        FEATURE_COLUMNS, lower, upper
    ):

        print(
            f"{name:20s} Lower: {low:.6f}  "
            f"Upper: {high:.6f}"
        )

    # Clip training data before calculating statistics
    np.clip(
        training_data, lower, upper, out=training_data
    )

    # Calculate normalization statistics
    mean = training_data.mean(
        axis=0, dtype=np.float64
    ).astype(np.float32)

    std = training_data.std(
        axis=0, dtype=np.float64
    ).astype(np.float32)

    std[std == 0] = 1

    del training_data

    # Clip and normalize all three datasets
    for features in stock_features:

        np.clip(features, lower, upper, out=features)

        features -= mean
        features /= std

    # Combine sequence indices into compact NumPy arrays
    train_indices = np.concatenate(train_indices, axis=0)
    val_indices = np.concatenate(val_indices, axis=0)
    test_indices = np.concatenate(test_indices, axis=0)

    train_dataset = StockDataset(
        stock_features,
        stock_targets,
        train_indices
    )

    val_dataset = StockDataset(
        stock_features,
        stock_targets,
        val_indices
    )

    test_dataset = StockDataset(
        stock_features,
        stock_targets,
        test_indices
    )

    # Save normalization statistics and clipping thresholds
    np.savez(
        BASE_DIR / "normalization.npz",
        mean=mean,
        std=std,
        lower=lower,
        upper=upper,
        features=FEATURE_COLUMNS
    )

    print("\n" + "=" * 65)
    print("DATASET SUMMARY")
    print("=" * 65)

    print(f"Stocks retained:           {len(stock_features):,}")
    print(f"Sequences rejected:        {rejected_sequences:,}")

    print(f"\nTraining sequences:        {len(train_dataset):,}")
    print(f"Validation sequences:      {len(val_dataset):,}")
    print(f"Testing sequences:         {len(test_dataset):,}")

    total = (
        len(train_dataset)
        + len(val_dataset)
        + len(test_dataset)
    )

    print(f"Total sequences:           {total:,}")

    print("\nSPLIT PERCENTAGES")

    print(f"Training:   {len(train_dataset) / total:.2%}")
    print(f"Validation: {len(val_dataset) / total:.2%}")
    print(f"Testing:    {len(test_dataset) / total:.2%}")

    print("\nNORMALIZATION STATISTICS")

    for name, mu, sigma in zip(
        FEATURE_COLUMNS, mean, std
    ):

        print(
            f"{name:20s} Mean: {mu:.6f}  "
            f"Std: {sigma:.6f}"
        )

    return train_dataset, val_dataset, test_dataset


def create_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size=BATCH_SIZE,
    num_workers=0
):

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader


def print_class_distribution(name, dataset):

    up = 0

    stock_ids = dataset.indices[:, 0]

    for stock_id in np.unique(stock_ids):

        left = np.searchsorted(
            stock_ids, stock_id, side="left"
        )

        right = np.searchsorted(
            stock_ids, stock_id, side="right"
        )

        endpoints = dataset.indices[left:right, 1]

        up += int(
            (dataset.stock_targets[stock_id][endpoints] == 1).sum()
        )

    down = len(dataset) - up

    print(f"\n{name.upper()} CLASS DISTRIBUTION")

    print(f"Up:                 {up:,} ({up / len(dataset):.2%})")
    print(f"Down or unchanged:  {down:,} ({down / len(dataset):.2%})")


if __name__ == "__main__":

    train_dataset, val_dataset, test_dataset = build_datasets()

    print_class_distribution("Training", train_dataset)
    print_class_distribution("Validation", val_dataset)
    print_class_distribution("Testing", test_dataset)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset
    )

    X, y = next(iter(train_loader))

    print("\n" + "=" * 65)
    print("BATCH VERIFICATION")
    print("=" * 65)

    print("Input shape:", X.shape)
    print("Target shape:", y.shape)

    print("Input data type:", X.dtype)
    print("Target data type:", y.dtype)

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    print("All inputs finite:", torch.isfinite(X).all().item())

    print("\nDataset preparation complete.")
