from pathlib import Path
import pandas as pd
from collections import Counter


# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


# Define property files
property_files = [
    RAW_DATA_DIR / "item_properties_part1.csv",
    RAW_DATA_DIR / "item_properties_part2.csv"
]


# Initialize statistics
total_rows = 0
unique_items = set()
property_counts = Counter()
category_samples = []


# Read files in chunks
for file_path in property_files:

    print(f"\nProcessing: {file_path.name}")

    for chunk in pd.read_csv(file_path, chunksize=300000):

        total_rows += len(chunk)

        # Count property types
        property_counts.update(
            chunk["property"].value_counts().to_dict()
        )

        # Collect unique item IDs
        unique_items.update(
            chunk["itemid"].dropna().unique()
        )

        # Collect category examples
        if len(category_samples) < 10:

            category_rows = chunk[
                chunk["property"] == "categoryid"
            ][["timestamp", "itemid", "value"]]

            remaining = 10 - len(category_samples)

            category_samples.extend(
                category_rows.head(remaining).to_dict("records")
            )


# Display results
print("\n========== Item Properties Summary ==========")

print("Total records:", total_rows)

print("Unique items:", len(unique_items))

print("Unique property types:", len(property_counts))

print("\nTop 20 properties:")

for name, count in property_counts.most_common(20):
    print(name, count)

print("\nCategory ID examples:")

print(pd.DataFrame(category_samples).to_string(index=False))