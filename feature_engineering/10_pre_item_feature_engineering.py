from pathlib import Path
import pandas as pd


# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# Read event timestamps only
events_path = PROCESSED_DIR / "events_clean.csv"

# ------------------------------------------
# 10.1 trainning set splitting using timestamp
# ------------------------------------------
# Read event timestamps only
event_timestamps = pd.read_csv(
    events_path,
    usecols=["timestamp"]
)

# Ensure timestamps are numeric
event_timestamps["timestamp"] = pd.to_numeric(
    event_timestamps["timestamp"],
    errors="coerce"
)
event_timestamps = event_timestamps["timestamp"].dropna()

# Determine training cutoff
train_cutoff = int(
    event_timestamps.quantile(0.8)
)

# Display timestamp information
print("Earliest event timestamp:",
      int(event_timestamps.min()))

print("Latest event timestamp:",
      int(event_timestamps.max()))

print("Training cutoff:",
      train_cutoff)

print("Training cutoff (UTC):",
      pd.to_datetime(train_cutoff, unit="ms", utc=True))

print("Events before or at cutoff:",
      (event_timestamps <= train_cutoff).sum())

print("Events after cutoff:",
      (event_timestamps > train_cutoff).sum())





# ------------------------------------------
# 10.2 Build item property snapshots
# ------------------------------------------

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

property_files = [
    RAW_DATA_DIR / "item_properties_part1.csv",
    RAW_DATA_DIR / "item_properties_part2.csv"
]


def load_latest_properties(file_path, cutoff, chunksize=300_000):

    latest_chunks = []

    # Read the CSV file in smaller batches
    for chunk in pd.read_csv(
        file_path,
        chunksize=chunksize,
        dtype={
            "property": "string",
            "value": "string"
        }
    ):

        # Remove invalid timestamps
        chunk = chunk.dropna(subset=["timestamp"])

        # Keep records before or at the training cutoff
        chunk = chunk[
            chunk["timestamp"] <= cutoff
        ].copy()

        if chunk.empty:
            continue

        # Sort records by timestamp
        chunk = chunk.sort_values("timestamp")

        # Keep the latest record for each item-property pair
        chunk = chunk.drop_duplicates(
            subset=["itemid", "property"],
            keep="last"
        )

        latest_chunks.append(chunk)

    # Combine the processed chunks
    if not latest_chunks:
        return pd.DataFrame(
            columns=["timestamp", "itemid", "property", "value"]
        )

    result = pd.concat(
        latest_chunks,
        ignore_index=True
    )

    # Find the latest record across all chunks
    result = result.sort_values("timestamp")

    result = result.drop_duplicates(
        subset=["itemid", "property"],
        keep="last"
    )

    return result.reset_index(drop=True)


# Process both item property files
latest_parts = []

for file_path in property_files:

    print(f"\nProcessing: {file_path.name}")

    latest = load_latest_properties(
        file_path,
        train_cutoff
    )

    print("Records after filtering:", len(latest))

    latest_parts.append(latest)


# Combine the two processed datasets
item_properties = pd.concat(
    latest_parts,
    ignore_index=True
)

# Remove duplicate item-property pairs across files
item_properties = item_properties.sort_values("timestamp")

item_properties = item_properties.drop_duplicates(
    subset=["itemid", "property"],
    keep="last"
)

item_properties = item_properties.reset_index(drop=True)


# Display summary
print("\n========== Item Feature Snapshot ==========")

print("Total records:", len(item_properties))

print("Unique items:", item_properties["itemid"].nunique())

print("Unique properties:", item_properties["property"].nunique())

print("Remaining duplicate pairs:",
      item_properties.duplicated(
          subset=["itemid", "property"]
      ).sum())

print("Latest property timestamp:",
      pd.to_datetime(
          item_properties["timestamp"].max(),
          unit="ms",
          utc=True
      ))


# Save processed data
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

output_path = (
    PROCESSED_DIR / "item_properties_asof_cutoff.csv"
)

item_properties.to_csv(
    output_path,
    index=False
)

print("\nSaved to:", output_path)