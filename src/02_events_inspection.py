from pathlib import Path
import pandas as pd

# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate the events dataset
events_path = PROJECT_ROOT / "data" / "raw" / "events.csv"

# Read the complete dataset
events = pd.read_csv(events_path)

# 1. Display dataset shape
print("Dataset shape:")
print(events.shape)

# 2. Display column names
print("\nColumns:")
print(events.columns.tolist())

# 3. Display the first 10 rows
print("\nFirst 10 rows:")
print(events.head(10).to_string(index=False))

# 4. Display data types
print("\nData types:")
print(events.dtypes)

# 5. Get all unique event types
event_list = events["event"].unique().tolist()

print("\nUnique event types:")
print(event_list)

