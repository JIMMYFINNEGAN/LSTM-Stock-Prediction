from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "cleaned_data"
PREPARED_DIR = BASE_DIR / "prepared_data"

PREPARED_DIR.mkdir(exist_ok=True)

LOOKBACK = 60
HORIZON = 1
VOLUME_WINDOW = 20

FEATURE_COLUMNS = [
    "Daily_Return",
    "Opening_Gap",
    "Intraday_Return",
    "Daily_Range",
    "Relative_Volume"
]

csv_files = sorted(CLEAN_DIR.glob("*.csv"))

stocks_saved = 0
stocks_excluded = 0
total_rows = 0
total_valid_features = 0
total_sequences = 0
total_up = 0
total_down = 0

print(f"Preparing {len(csv_files):,} stock files...\n")

for i, file in enumerate(csv_files, start=1):

    df = pd.read_csv(file)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    valid = df["Valid"].eq(1)

    # Mask invalid observations
    prices = df[
        ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    ].where(valid, axis=0)

    # Calculate adjustment factor for opening prices
    adjustment_factor = prices["Adj Close"] / prices["Close"]

    adjusted_open = prices["Open"] * adjustment_factor

    previous_close = prices["Adj Close"].shift(1)

    # Feature 1: Daily adjusted closing return
    df["Daily_Return"] = (
        prices["Adj Close"] / previous_close - 1
    )

    # Feature 2: Opening gap
    df["Opening_Gap"] = (
        adjusted_open / previous_close - 1
    )

    # Feature 3: Intraday return
    df["Intraday_Return"] = (
        prices["Close"] / prices["Open"] - 1
    )

    # Feature 4: Daily price range
    df["Daily_Range"] = (
        (prices["High"] - prices["Low"]) / prices["Open"]
    )

    # Feature 5: Relative trading volume
    average_volume = (
        prices["Volume"]
        .shift(1)
        .rolling(VOLUME_WINDOW, min_periods=VOLUME_WINDOW)
        .mean()
    )

    df["Relative_Volume"] = (
        prices["Volume"] / average_volume - 1
    )

    # Remove infinite feature values
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    )

    # Identify rows with all five valid features
    feature_valid = (
        df[FEATURE_COLUMNS].notna().all(axis=1)
        & valid
    )

    df["Feature_Valid"] = feature_valid.astype(int)

    # Calculate next-day adjusted closing price
    future_close = prices["Adj Close"].shift(-HORIZON)

    # Generate binary classification target
    target_valid = (
        prices["Adj Close"].notna()
        & future_close.notna()
    )

    df["Target"] = np.nan

    df.loc[target_valid, "Target"] = (
        future_close[target_valid]
        > prices.loc[target_valid, "Adj Close"]
    ).astype(int)

    # Record the date associated with the target
    df["Target_Date"] = df["Date"].shift(-HORIZON)

    # Identify potential 60-day training sequences
    valid_window = (
        df["Feature_Valid"]
        .rolling(LOOKBACK, min_periods=LOOKBACK)
        .sum()
        .eq(LOOKBACK)
    )

    sequence_valid = valid_window & target_valid

    df["Sequence_Valid"] = sequence_valid.astype(int)

    sequence_count = int(sequence_valid.sum())

    # Exclude stocks without usable sequences
    if sequence_count == 0:
        stocks_excluded += 1
        continue

    # Count classification labels
    total_up += int(
        (df.loc[sequence_valid, "Target"] == 1).sum()
    )

    total_down += int(
        (df.loc[sequence_valid, "Target"] == 0).sum()
    )

    # Save prepared data
    output_columns = [
        "Date",
        "Adj Close",
        *FEATURE_COLUMNS,
        "Feature_Valid",
        "Target",
        "Target_Date",
        "Sequence_Valid"
    ]

    df[output_columns].to_csv(
        PREPARED_DIR / file.name,
        index=False
    )

    stocks_saved += 1
    total_rows += len(df)
    total_valid_features += int(feature_valid.sum())
    total_sequences += sequence_count

    if i % 500 == 0:
        print(f"Processed {i:,} / {len(csv_files):,} files")


print("\n" + "=" * 65)
print("DATA PREPARATION SUMMARY")
print("=" * 65)

print(f"Input stocks:             {len(csv_files):,}")
print(f"Stocks retained:          {stocks_saved:,}")
print(f"Stocks excluded:          {stocks_excluded:,}")

print()

print(f"Observations saved:       {total_rows:,}")
print(f"Valid feature rows:       {total_valid_features:,}")
print(f"Potential sequences:      {total_sequences:,}")

print("\nCLASS DISTRIBUTION")

if total_sequences > 0:

    up_percentage = total_up / total_sequences * 100
    down_percentage = total_down / total_sequences * 100

    print(f"Up:                       {total_up:,} "
          f"({up_percentage:.2f}%)")

    print(f"Down or unchanged:        {total_down:,} "
          f"({down_percentage:.2f}%)")

print("\nInput window:", LOOKBACK)
print("Prediction horizon:", HORIZON)
print("Number of features:", len(FEATURE_COLUMNS))

print("\nPrepared files saved to prepared_data/")
print("Original and cleaned data were not modified.")