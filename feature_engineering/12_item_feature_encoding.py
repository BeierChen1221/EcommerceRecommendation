from pathlib import Path

from sklearn.preprocessing import OneHotEncoder

import pandas as pd
import numpy as np

from scipy.sparse import save_npz
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR = PROCESSED_DIR


## 12.1 Property Cardinality Analysis
properties_path = (
    PROCESSED_DIR / "item_properties_asof_cutoff.csv"
)

item_properties = pd.read_csv(
    properties_path,
    usecols=["itemid", "property", "value"],
    dtype={
        "itemid": "int32",
        "property": "string",
        "value": "string"
    }
)

print("Dataset shape:", item_properties.shape)
print("Unique items:", item_properties["itemid"].nunique())
print("Unique properties:", item_properties["property"].nunique())

property_summary = (
    item_properties.groupby("property")
    .agg(
        record_count=("itemid", "size"),
        unique_items=("itemid", "nunique"),
        unique_values=("value", "nunique")
    )
    .reset_index()
    .sort_values(
        "unique_values",
        ascending=False
    )
)

print("\nProperty Cardinality Summary:")

print(property_summary.head(20).to_string(index=False))

print("\nTotal property types:", len(property_summary))

output_path = OUTPUT_DIR / "property_cardinality_summary.csv"

property_summary.to_csv(output_path, index=False)

print("\nSummary saved to:", output_path)

print(
    property_summary[
        property_summary["property"].isin(
            ["categoryid", "available"]
        )
    ].to_string(index=False)
)

# Step 3: Select relevant item properties

selected_properties = item_properties[
    item_properties["property"].isin(
        ["categoryid", "available"]
    )
][["itemid", "property", "value"]].copy()

print(
    "\nSelected property records:", 
    len(selected_properties)
    )

duplicate_pairs = selected_properties.duplicated(
    subset=["itemid", "property"]
).sum()

print(
    "Duplicated item-property pairs:",
      duplicate_pairs
      )

if duplicate_pairs == 0:

    # Create one row for each item
    all_item_ids = pd.Index(
        item_properties["itemid"].drop_duplicates(),
        name="itemid"
    )

    item_features = selected_properties.pivot(
        index="itemid",
        columns="property",
        values="value"
    )

    # Keep all items, including items without these properties
    item_features = item_features.reindex(all_item_ids)

    item_features = item_features.reset_index()

    # Convert values into numeric types
    item_features["categoryid"] = pd.to_numeric(
        item_features["categoryid"],
        errors="coerce"
    ).astype("Int64")

    item_features["available"] = pd.to_numeric(
        item_features["available"],
        errors="coerce"
    ).astype("Int64")

    print("\nItem Feature Table:")
    print("Dataset shape:", item_features.shape)
    print(item_features.head(10).to_string(index=False))

    print("\nMissing values:")
    print(item_features.isna().sum())

# Check availability distribution

print("\nAvailability Distribution:")

print(
    item_features["available"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nCategory ID Cardinality:")

print(
    item_features["categoryid"].nunique()
)



# Prepare category values
category_values = (
    item_features["categoryid"]
    .fillna(-1)
    .to_numpy(dtype="int64")
    .reshape(-1, 1)
)

# Exclude missing categories when fitting
valid_categories = category_values[
    category_values[:, 0] != -1
]

# Initialize encoder
encoder = OneHotEncoder(
    sparse_output=True,
    handle_unknown="ignore",
    dtype=np.float32
)

# Learn category values
encoder.fit(valid_categories)

# Transform all items
category_matrix = encoder.transform(category_values)

print("\nCategory Encoding Summary:")
print("Matrix shape:", category_matrix.shape)
print("Matrix type:", type(category_matrix))
print("Non-zero elements:", category_matrix.nnz)

# ==========================================
# Sparse Matrix Analysis
# ==========================================

total_elements = (
    category_matrix.shape[0] *
    category_matrix.shape[1]
)

density = (
    category_matrix.nnz / total_elements
) * 100

# Calculate sparse matrix memory
sparse_memory = (
    category_matrix.data.nbytes +
    category_matrix.indices.nbytes +
    category_matrix.indptr.nbytes
)

# Calculate dense matrix memory
dense_memory = (
    category_matrix.shape[0] *
    category_matrix.shape[1] *
    np.dtype(np.float32).itemsize
)

print("\nSparse Matrix Analysis:")

print("Total elements:", total_elements)

print("Matrix density (%):", density)

print(
    "Sparse memory (MB):",
    sparse_memory / (1024 ** 2)
)

print(
    "Dense memory (MB):",
    dense_memory / (1024 ** 2)
)


# ==========================================
# Step 5: Save Item Feature Matrix
# ==========================================

from pathlib import Path
from scipy.sparse import save_npz
import joblib

# Create output directory
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)


# Get item IDs in the same order as the feature matrix
item_ids = item_features["itemid"].to_numpy()

# Create unified item metadata
item_metadata = item_features.copy()

# Add matrix row index
item_metadata.insert(
    0,
    "row_index",
    np.arange(len(item_metadata))
)

# Check alignment
assert len(item_metadata) == category_matrix.shape[0]
assert item_metadata["itemid"].is_unique

# Save unified metadata
item_metadata.to_csv(
    output_dir / "item_metadata.csv",
    index=False
)

print("Unified item metadata saved!")
print("Total items:", len(item_metadata))
print("Columns:", item_metadata.columns.tolist())


# Check alignment and uniqueness
assert len(item_ids) == category_matrix.shape[0]
assert pd.Series(item_ids).is_unique

# Create item ID mapping
item_id_mapping = pd.DataFrame({
    "row_index": np.arange(len(item_ids)),
    "itemid": item_ids
})

# Save sparse category matrix
save_npz(
    output_dir / "item_category_matrix.npz",
    category_matrix
)

# Save item ID mapping
item_id_mapping.to_csv(
    output_dir / "item_id_mapping.csv",
    index=False
)

# Save encoder
joblib.dump(
    encoder,
    output_dir / "category_encoder.pkl"
)

# Save item metadata
item_metadata.to_csv(
    output_dir / "item_metadata.csv",
    index=False
)

print("\nFeature files saved successfully!")
print("Category matrix:", category_matrix.shape)
print("Item mapping:", len(item_id_mapping))
print("Output directory:", output_dir)
