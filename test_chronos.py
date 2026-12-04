from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

BASE_DIR = Path(__file__).resolve().parent
PREPARED_DIR = BASE_DIR / "prepared_data"

LOOKBACK = 60

FEATURE_COLUMNS = [
    "Daily_Return",
    "Opening_Gap",
    "Intraday_Return",
    "Daily_Range",
    "Relative_Volume"
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Load pretrained Chronos model
pipeline = Chronos2Pipeline.from_pretrained(
    "autogluon/chronos-2-small",
    device_map=device
)

print("Chronos loaded successfully!")

# Find a valid training example
for file in sorted(PREPARED_DIR.glob("*.csv")):
    df = pd.read_csv(file, parse_dates=["Date", "Target_Date"])

    valid = df[
        (df["Sequence_Valid"] == 1)
        & (df["Target_Date"] <= "2014-03-06")
    ]

    if not valid.empty:
        end = valid.index[0]
        break
else:
    raise ValueError("No valid training examples found.")

# Extract 60 days of historical features
window = df.iloc[end - LOOKBACK + 1:end + 1]

features = window[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

# Format inputs for Chronos
inputs = [{
    "target": features[:, 0],
    "past_covariates": {
        name: features[:, i]
        for i, name in enumerate(FEATURE_COLUMNS)
        if i != 0
    }
}]

# Predict the next trading day's return
quantiles, median = pipeline.predict_quantiles(
    inputs,
    prediction_length=1,
    quantile_levels=[0.1, 0.5, 0.9]
)

predicted_return = median[0][0, 0].item()
actual_return = df.iloc[end + 1]["Daily_Return"]

prediction = int(predicted_return > 0)
actual = int(df.iloc[end]["Target"])

print("\nFORECAST RESULTS")
print("Stock:", file.stem)
print("Input shape:", features.shape)
print("Forecast date:", df.iloc[end]["Target_Date"].date())
print(f"Predicted return: {predicted_return:.4%}")
print(f"Actual return:    {actual_return:.4%}")
print("Predicted direction:", "UP" if prediction else "DOWN")
print("Actual direction:", "UP" if actual else "DOWN")
print("Correct prediction:", prediction == actual)