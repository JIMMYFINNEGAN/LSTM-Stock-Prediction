
import numpy as np
import pandas as pd

from dataset import build_datasets, FEATURE_COLUMNS, LOOKBACK


def audit_features():

    train_dataset, _, _ = build_datasets()

    # Load original normalization statistics
    stats = np.load("normalization.npz")

    mean = stats["mean"]
    std = stats["std"]

    training_rows = []

    indices = train_dataset.indices
    stock_ids = indices[:, 0]

    print("\nCollecting training feature rows...")

    for stock_id in np.unique(stock_ids):

        left = np.searchsorted(
            stock_ids, stock_id, side="left"
        )

        right = np.searchsorted(
            stock_ids, stock_id, side="right"
        )

        endpoints = indices[left:right, 1]

        features = train_dataset.stock_features[stock_id]

        # Identify unique rows used in training sequences
        coverage = np.zeros(
            len(features) + 1, dtype=np.int32
        )

        np.add.at(
            coverage,
            endpoints - LOOKBACK + 1,
            1
        )

        np.add.at(
            coverage,
            endpoints + 1,
            -1
        )

        valid_rows = np.cumsum(coverage[:-1]) > 0

        # Reverse normalization to recover original values
        original_features = (
            features[valid_rows].astype(np.float64) * std
            + mean
        )

        training_rows.append(original_features)

    data = np.concatenate(training_rows, axis=0)

    df = pd.DataFrame(data, columns=FEATURE_COLUMNS)

    percentiles = [
        0.001,
        0.01,
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
        0.99,
        0.999
    ]

    print("\n" + "=" * 65)
    print("TRAINING FEATURE DISTRIBUTION AUDIT")
    print("=" * 65)

    print(f"Unique training observations: {len(df):,}")

    for feature in FEATURE_COLUMNS:

        values = df[feature]

        print("\n" + "-" * 65)
        print(feature)
        print("-" * 65)

        print(f"Minimum:  {values.min():,.6f}")
        print(f"Maximum:  {values.max():,.6f}")
        print(f"Mean:     {values.mean():,.6f}")
        print(f"Std:      {values.std():,.6f}")

        print("\nPercentiles:")

        for percentile in percentiles:

            value = values.quantile(percentile)

            print(
                f"{percentile * 100:6.1f}%: "
                f"{value:,.6f}"
            )

    print("\nFeature audit complete.")


if __name__ == "__main__":

    audit_features()
