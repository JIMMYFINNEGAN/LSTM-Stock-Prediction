from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
STOCK_DIR = BASE_DIR / "stocks"
CLEAN_DIR = BASE_DIR / "cleaned_data"

CLEAN_DIR.mkdir(exist_ok=True)

START_DATE = "2000-01-01"
MIN_DAYS = 65

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]
NUMERIC_COLUMNS = PRICE_COLUMNS + ["Volume"]

csv_files = sorted(STOCK_DIR.glob("*.csv"))

total_original_rows = 0
total_old_rows = 0
total_invalid_rows = 0
total_saved_rows = 0
total_valid_rows = 0

stocks_saved = 0
stocks_excluded = 0
excluded_rows = 0

print(f"Cleaning {len(csv_files):,} stock files...\n")

for i, file in enumerate(csv_files, start=1):

    df = pd.read_csv(file)

    total_original_rows += len(df)

    # Convert dates and numerical values
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove observations before January 2000
    old_rows = df["Date"] < START_DATE
    total_old_rows += int(old_rows.sum())

    df = df.loc[~old_rows].copy()

    # Sort chronologically
    df = df.sort_values("Date").reset_index(drop=True)

    # Identify missing values
    missing_values = df[NUMERIC_COLUMNS].isna().any(axis=1)

    # Identify invalid prices
    invalid_prices = (df[PRICE_COLUMNS] <= 0).any(axis=1)

    # Identify inconsistent OHLC prices
    invalid_ohlc = (
        (df["High"] < df["Low"]) |
        (df["High"] < df["Open"]) |
        (df["High"] < df["Close"]) |
        (df["Low"] > df["Open"]) |
        (df["Low"] > df["Close"])
    )

    # Identify invalid volume
    invalid_volume = df["Volume"] < 0

    # Combine all invalid conditions
    invalid = (
        missing_values |
        invalid_prices |
        invalid_ohlc |
        invalid_volume |
        df["Date"].isna()
    )

    total_invalid_rows += int(invalid.sum())

    # Preserve invalid rows but mark them
    df["Valid"] = (~invalid).astype(int)

    # Check for at least 65 consecutive valid observations
    groups = df["Valid"].eq(0).cumsum()

    valid_runs = df["Valid"].groupby(groups).sum()

    longest_valid_run = (
        int(valid_runs.max()) if not valid_runs.empty else 0
    )

    if longest_valid_run < MIN_DAYS:
        stocks_excluded += 1
        excluded_rows += len(df)
        continue

    # Save cleaned stock data
    df.to_csv(CLEAN_DIR / file.name, index=False)

    stocks_saved += 1
    total_saved_rows += len(df)
    total_valid_rows += int(df["Valid"].sum())

    if i % 500 == 0:
        print(f"Processed {i:,} / {len(csv_files):,} files")


# Print final cleaning summary
print("\n" + "=" * 65)
print("DATA CLEANING SUMMARY")
print("=" * 65)

print(f"Original stock files:          {len(csv_files):,}")
print(f"Stocks retained:               {stocks_saved:,}")
print(f"Stocks excluded:               {stocks_excluded:,}")

print()

print(f"Original observations:         {total_original_rows:,}")
print(f"Rows removed before 2000:      {total_old_rows:,}")
print(f"Invalid rows identified:       {total_invalid_rows:,}")
print(f"Rows in excluded stocks:       {excluded_rows:,}")
print(f"Total rows saved:              {total_saved_rows:,}")
print(f"Valid rows saved:              {total_valid_rows:,}")
print(f"Invalid rows saved:            "
      f"{total_saved_rows - total_valid_rows:,}")

if total_original_rows > 0:
    retained = total_valid_rows / total_original_rows * 100
    print(f"Valid original data retained:  {retained:.2f}%")

print("\nCleaned files saved to cleaned_data/")
print("Original data was not modified.")