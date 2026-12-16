from pathlib import Path
import pandas as pd


# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


# Define property files
property_files = [
    RAW_DATA_DIR / "item_properties_part1.csv",
    RAW_DATA_DIR / "item_properties_part2.csv"
]


# Store category records
category_frames = []


# Read files in chunks
for file_path in property_files:

    for chunk in pd.read_csv(file_path, chunksize=300000):

        # Select category ID records
        category_chunk = chunk[
            chunk["property"] == "categoryid"
        ][["timestamp", "itemid", "value"]].copy()

        if not category_chunk.empty:
            category_chunk["value"] = pd.to_numeric(
                category_chunk["value"],
                errors="coerce"
            )

            category_frames.append(category_chunk)


# Combine category records
item_categories = pd.concat(
    category_frames,
    ignore_index=True
)


# Load category tree
category_tree = pd.read_csv(
    RAW_DATA_DIR / "category_tree.csv"
)


# Basic statistics
print("Total category records:", len(item_categories))

print(
    "Unique items:",
    item_categories["itemid"].nunique()
)

print(
    "Unique category IDs:",
    item_categories["value"].nunique()
)


# Check whether categories exist in category tree
tree_ids = set(category_tree["categoryid"])

item_category_ids = set(
    item_categories["value"].dropna().astype("int64")
)

unknown_categories = item_category_ids - tree_ids

print(
    "\nCategories not found in category tree:",
    len(unknown_categories)
)


# Check items with multiple categories
category_counts = (
    item_categories.groupby("itemid")["value"].nunique()
)

multiple_categories = category_counts[category_counts > 1]

print(
    "\nItems with multiple category IDs:",
    len(multiple_categories)
)


# Check conflicting categories at the same timestamp
timestamp_category_counts = (
    item_categories.groupby(["itemid", "timestamp"])["value"].nunique()
)

conflicts = timestamp_category_counts[
    timestamp_category_counts > 1
]

print(
    "\nConflicting item-timestamp pairs:",
    len(conflicts)
)

# Display unknown category IDs
print("\nUnknown category IDs:")

print(sorted(unknown_categories))


# Display their frequencies
unknown_records = item_categories[
    item_categories["value"].isin(unknown_categories)
]

print("\nUnknown category frequencies:")

print(
    unknown_records["value"]
    .value_counts()
    .to_string()
)

# Select 5 items with the most different categories
sample_items = (
    multiple_categories
    .sort_values(ascending=False)
    .head(5)
    .index
)

# Display their category histories
print("\nCategory history examples:")

examples = item_categories[
    item_categories["itemid"].isin(sample_items)
].sort_values(["itemid", "timestamp"])

print(examples.to_string(index=False))