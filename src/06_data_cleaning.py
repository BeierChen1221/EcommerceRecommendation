from pathlib import Path
import pandas as pd

# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate raw dataset
events_path = PROJECT_ROOT / "data" / "raw" / "events.csv"

# Read original dataset
events = pd.read_csv(events_path)

#删除重复记录
# Remove exact duplicate records
events_clean = events.drop_duplicates().copy()

#检查清洗结果
# Compare original and cleaned datasets
print("Original records:", len(events))
print("Cleaned records:", len(events_clean))

print("Removed records:",
      len(events) - len(events_clean))

# Verify remaining duplicates
print("Remaining duplicates:",
      events_clean.duplicated().sum())

#保存
# Create processed data directory
processed_dir = PROJECT_ROOT / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

# Save cleaned dataset
output_path = processed_dir / "events_clean.csv"

events_clean.to_csv(
    output_path,
    index=False
)

print("\nCleaned dataset saved to:", output_path)