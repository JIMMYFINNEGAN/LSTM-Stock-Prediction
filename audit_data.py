from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

STOCK_DIR = Path(__file__).resolve().parent / "stocks"

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]
NUMERIC_COLUMNS = PRICE_COLUMNS + ["Volume"]
REQUIRED_COLUMNS = ["Date"] + NUMERIC_COLUMNS

# Minimum history for a 60-day window and 5-day prediction
MIN_DAYS = 65

# Flag daily returns greater than 50% in either direction
EXTREME_RETURN = 0.50

csv_files = sorted(STOCK_DIR.glob("*.csv"))

total_rows = 0
rows_affected = Counter()
stocks_affected = Counter()

unreadable_files = []
missing_column_files = []

print(f"Auditing {len(csv_files):,} stock files...\n")

for i, file in enumerate(csv_files, start=1):

    try:
        df = pd.read_csv(file)
    except Exception:
        unreadable_files.append(file.name)
        continue

    total_rows += len(df)

    # Check that all required columns exist
    if not all(col in df.columns for col in REQUIRED_COLUMNS):
        missing_column_files.append(file.name)
        continue

    # Convert dates and numerical values
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    )

    # Check date ordering before sorting
    if not df["Date"].dropna().is_monotonic_increasing:
        stocks_affected["Unsorted dates"] += 1

    # Check insufficient history
    if len(df) < MIN_DAYS:
        stocks_affected["Insufficient history"] += 1

    # Sort chronologically for return calculations
    df = df.sort_values("Date")

    # Calculate daily adjusted closing returns
    daily_returns = df["Adj Close"].pct_change(fill_method=None)

    # Data quality checks
    checks = {
        "Missing numeric values":
            df[NUMERIC_COLUMNS].isna().any(axis=1),

        "Invalid dates":
            df["Date"].isna(),

        "Duplicate dates":
            df["Date"].notna() & df["Date"].duplicated(),

        "Zero or negative prices":
            (df[PRICE_COLUMNS] <= 0).any(axis=1),

        "Negative volume":
            df["Volume"] < 0,

        "Zero volume":
            df["Volume"] == 0,

        "Extreme daily returns":
            daily_returns.abs() > EXTREME_RETURN,

        "Inconsistent OHLC prices":
            (df["High"] < df["Low"]) |
            (df["High"] < df["Open"]) |
            (df["High"] < df["Close"]) |
            (df["Low"] > df["Open"]) |
            (df["Low"] > df["Close"])
    }

    # Count affected rows and stocks
    for issue, mask in checks.items():
        count = int(mask.sum())

        rows_affected[issue] += count

        if count > 0:
            stocks_affected[issue] += 1

    # Display progress every 500 files
    if i % 500 == 0:
        print(f"Processed {i:,} / {len(csv_files):,} files")


# Print final audit results
print("\n" + "=" * 75)
print("DATA QUALITY AUDIT")
print("=" * 75)

print(f"Total stock files: {len(csv_files):,}")
print(f"Total readable observations: {total_rows:,}")
print(f"Unreadable files: {len(unreadable_files):,}")
print(f"Files missing required columns: {len(missing_column_files):,}")

print()

print(f"{'Issue':<30}{'Rows':>15}{'Stocks':>12}{'Row %':>12}")
print("-" * 69)

for issue, count in rows_affected.items():

    percentage = (count / total_rows * 100) if total_rows else 0

    print(
        f"{issue:<30}"
        f"{count:>15,}"
        f"{stocks_affected[issue]:>12,}"
        f"{percentage:>11.4f}%"
    )

print("-" * 69)

print(f"Stocks with unsorted dates: "
      f"{stocks_affected['Unsorted dates']:,}")

print(f"Stocks with insufficient history: "
      f"{stocks_affected['Insufficient history']:,}")

print("\nAudit complete. No original data was modified.")