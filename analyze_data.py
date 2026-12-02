
from pathlib import Path
import csv

# Folder containing the individual stock CSV files
data_folder = Path(__file__).resolve().parent / "stocks"

total_rows = 0
valid_stocks = 0
short_stocks = 0
empty_stocks = 0
stock_counts = []

csv_files = list(data_folder.glob("*.csv"))

for file in csv_files:
    with open(file, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader, None)  # Skip header
        rows = sum(1 for row in reader if row)

    total_rows += rows
    stock_counts.append(rows)

    if rows >= 65:
        valid_stocks += 1
    elif rows > 0:
        short_stocks += 1
    else:
        empty_stocks += 1

print("\nSTOCK DATASET ANALYSIS")
print("---------------------------")
print(f"Total CSV files: {len(csv_files):,}")
print(f"Total daily observations: {total_rows:,}")
print(f"Stocks with 65+ days: {valid_stocks:,}")
print(f"Stocks with 1-64 days: {short_stocks:,}")
print(f"Empty stock files: {empty_stocks:,}")

if stock_counts:
    print(f"Average days per stock: {total_rows / len(csv_files):,.0f}")
    print(f"Longest stock history: {max(stock_counts):,} days")
    print(f"Shortest stock history: {min(stock_counts):,} days")

# Potential 60-day sequences with a 5-day prediction horizon
potential_sequences = sum(
    max(0, rows - 64) for rows in stock_counts
)

print(f"\nPotential training sequences: {potential_sequences:,}")
print("(Before cleaning and train/validation/test splitting)")
