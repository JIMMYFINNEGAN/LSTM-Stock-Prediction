from pathlib import Path
from collections import Counter
import pandas as pd

STOCK_DIR = Path(__file__).resolve().parent / "stocks"

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]

csv_files = sorted(STOCK_DIR.glob("*.csv"))

invalid_by_column = Counter()
invalid_by_decade = Counter()
total_by_decade = Counter()

invalid_prices = 0
inconsistent_ohlc = 0
zero_volume = 0

price_ohlc_overlap = 0
price_volume_overlap = 0
ohlc_volume_overlap = 0

print(f"Auditing {len(csv_files):,} stock files...\n")

for i, file in enumerate(csv_files, start=1):

    df = pd.read_csv(file)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in PRICE_COLUMNS + ["Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Identify invalid prices
    bad_prices = (df[PRICE_COLUMNS] <= 0).any(axis=1)

    # Identify inconsistent OHLC prices
    bad_ohlc = (
        (df["High"] < df["Low"]) |
        (df["High"] < df["Open"]) |
        (df["High"] < df["Close"]) |
        (df["Low"] > df["Open"]) |
        (df["Low"] > df["Close"])
    )

    # Identify zero-volume days
    no_volume = df["Volume"] == 0

    # Count individual issues
    invalid_prices += int(bad_prices.sum())
    inconsistent_ohlc += int(bad_ohlc.sum())
    zero_volume += int(no_volume.sum())

    # Count overlapping issues
    price_ohlc_overlap += int((bad_prices & bad_ohlc).sum())
    price_volume_overlap += int((bad_prices & no_volume).sum())
    ohlc_volume_overlap += int((bad_ohlc & no_volume).sum())

    # Count invalid prices in each column
    for col in PRICE_COLUMNS:
        invalid_by_column[col] += int((df[col] <= 0).sum())

    # Group observations by decade
    decades = (df["Date"].dt.year // 10) * 10

    for decade, count in decades.value_counts().items():
        total_by_decade[int(decade)] += int(count)

    for decade, count in decades[bad_prices].value_counts().items():
        invalid_by_decade[int(decade)] += int(count)

    if i % 500 == 0:
        print(f"Processed {i:,} / {len(csv_files):,} files")


print("\n" + "=" * 65)
print("DETAILED DATA AUDIT")
print("=" * 65)

print("\nISSUE OVERLAP")
print(f"Invalid prices: {invalid_prices:,}")
print(f"Inconsistent OHLC: {inconsistent_ohlc:,}")
print(f"Zero volume: {zero_volume:,}")

print(f"\nInvalid prices AND inconsistent OHLC: "
      f"{price_ohlc_overlap:,}")

print(f"Invalid prices AND zero volume: "
      f"{price_volume_overlap:,}")

print(f"Inconsistent OHLC AND zero volume: "
      f"{ohlc_volume_overlap:,}")

print(f"\nUnique rows with invalid prices OR inconsistent OHLC: "
      f"{invalid_prices + inconsistent_ohlc - price_ohlc_overlap:,}")

print("\nINVALID PRICES BY COLUMN")

for col in PRICE_COLUMNS:
    print(f"{col:<15}{invalid_by_column[col]:>15,}")

print("\nINVALID PRICE ROWS BY DECADE")

print(f"{'Decade':<12}{'Total Rows':>15}"
      f"{'Invalid Rows':>15}{'Invalid %':>15}")

for decade in sorted(total_by_decade):

    total = total_by_decade[decade]
    invalid = invalid_by_decade[decade]
    percentage = invalid / total * 100

    print(
        f"{str(decade) + 's':<12}"
        f"{total:>15,}"
        f"{invalid:>15,}"
        f"{percentage:>14.4f}%"
    )

print("\nDetailed audit complete. No data was modified.")