
from pathlib import Path
import pandas as pd

import numpy as np
from scipy.sparse import (
    coo_matrix,
    save_npz,
    load_npz,
    csr_matrix,
    vstack
)

# ==========================================
# Step 1: User Behavior Data Analysis
# ==========================================

# 1. Load cleaned event data
root_dir = Path(__file__).resolve().parents[1]

events_path = (
    root_dir / "data" / "processed" / "events_clean.csv"
)

events = pd.read_csv(events_path)

# 2. Basic dataset information
print("Dataset shape:", events.shape)

print("\nColumns:")
print(events.columns.tolist())

print("\nFirst 5 records:")
print(events.head())

# 3. Event distribution
event_counts = events["event"].value_counts()

print("\nEvent distribution:")
print(event_counts)

# Calculate the percentage of each event
event_percentage = (
    events["event"].value_counts(normalize=True) * 100
).round(2)

print("\nEvent percentage (%):")
print(event_percentage)

# 4. Unique users and items
print("\nUnique users:", events["visitorid"].nunique())

print("Unique items:", events["itemid"].nunique())

# 5. Check missing values in important columns
print("\nMissing values:")
print(
    events[
        ["timestamp", "visitorid", "event", "itemid"]
    ].isnull().sum()
)

# 6. Analyze timestamp range
timestamps = pd.to_datetime(
    events["timestamp"], unit="ms"
)

print("\nTime range:")
print("Start:", timestamps.min())
print("End:", timestamps.max())

print("\nStep 1 completed!")


# ==========================================
# Step 2: Event Weighting
# ==========================================

# 1. Define behavior weights
event_weights = {
    "view": 1,
    "addtocart": 3,
    "transaction": 5
}

# 2. Convert event types into numerical weights
events["event_weight"] = events["event"].map(
    event_weights
)

# 3. Check whether all events have been mapped
print("\nMissing event weights:")
print(events["event_weight"].isnull().sum())

# 4. Calculate weighted statistics
weight_summary = events.groupby("event").agg(
    event_count=("event", "size"),
    weight_per_event=("event_weight", "first"),
    total_weight=("event_weight", "sum")
)

# 5. Calculate weighted percentage
weight_summary["weighted_percentage"] = (
    weight_summary["total_weight"]
    / weight_summary["total_weight"].sum()
    * 100
).round(2)

print("\nEvent Weight Summary:")
print(weight_summary)

print("\nTotal interaction weight:")
print(events["event_weight"].sum())

print("\nStep 2 completed!")


# ==========================================
# Step 3: User-Item Interaction Aggregation
# ==========================================

# 1. Create behavior indicator columns
events["view_count"] = (
    events["event"] == "view"
).astype("int8")

events["addtocart_count"] = (
    events["event"] == "addtocart"
).astype("int8")

events["transaction_count"] = (
    events["event"] == "transaction"
).astype("int8")


# 2. Aggregate interactions by user and item
user_item_interactions = (
    events.groupby(
        ["visitorid", "itemid"],
        as_index=False,
        sort=False
    )
    .agg(
        interaction_count=("event", "size"),
        interaction_score=("event_weight", "sum"),
        view_count=("view_count", "sum"),
        addtocart_count=("addtocart_count", "sum"),
        transaction_count=("transaction_count", "sum"),
        last_interaction=("timestamp", "max")
    )
)


# 3. Check the aggregated dataset
print("\nUser-Item Interaction Table:")
print("Dataset shape:", user_item_interactions.shape)

print("\nFirst 10 records:")
print(user_item_interactions.head(10))


# 4. Check unique users and items
print("\nUnique users:",
      user_item_interactions["visitorid"].nunique())

print("Unique items:",
      user_item_interactions["itemid"].nunique())


# 5. Check duplicated user-item pairs
duplicate_pairs = user_item_interactions.duplicated(
    subset=["visitorid", "itemid"]
).sum()

print("\nDuplicated user-item pairs:", duplicate_pairs)


# 6. Check interaction score statistics
print("\nInteraction score statistics:")
print(
    user_item_interactions["interaction_score"].describe()
)


# 7. Save the aggregated table
output_path = (
    root_dir / "data" / "processed"
    / "user_item_interactions.csv"
)

user_item_interactions.to_csv(
    output_path,
    index=False
)

print("\nInteraction table saved to:", output_path)

print("\nStep 3 completed!")


# ==========================================
# Step 4: Build User-Item Sparse Matrix
# ==========================================

output_dir = root_dir / "data" / "processed"

metadata_path = output_dir / "item_metadata.csv"
category_matrix_path = output_dir / "item_category_matrix.npz"

# 1. Load existing item metadata
item_metadata = pd.read_csv(metadata_path)

item_metadata["itemid"] = (
    item_metadata["itemid"].astype("int64")
)

item_metadata["row_index"] = (
    item_metadata["row_index"].astype("int32")
)

item_metadata = item_metadata.sort_values(
    "row_index"
).reset_index(drop=True)

# Check existing mapping
print("\nOriginal item metadata:", len(item_metadata))

print(
    "Duplicate item IDs:",
    item_metadata["itemid"].duplicated().sum()
)

print(
    "Duplicate row indices:",
    item_metadata["row_index"].duplicated().sum()
)

# Check row indices are continuous
if not np.array_equal(
    item_metadata["row_index"].to_numpy(),
    np.arange(len(item_metadata))
):
    raise ValueError("Existing row_index is not continuous.")

# 2. Load original category matrix
category_matrix = load_npz(
    category_matrix_path
).tocsr()

if category_matrix.shape[0] != len(item_metadata):
    raise ValueError(
        "Category matrix and metadata row counts do not match."
    )

print("Original category matrix:", category_matrix.shape)

# 3. Find interaction items missing from metadata
interaction_item_ids = np.sort(
    user_item_interactions["itemid"].unique()
)

existing_item_ids = item_metadata["itemid"].to_numpy()

missing_item_ids = np.setdiff1d(
    interaction_item_ids,
    existing_item_ids
)

print("\nMissing unique items:", len(missing_item_ids))

# 4. Append missing items to metadata
start_row = len(item_metadata)

new_item_metadata = pd.DataFrame({
    "row_index": np.arange(
        start_row,
        start_row + len(missing_item_ids),
        dtype=np.int32
    ),
    "itemid": missing_item_ids.astype(np.int64),
    "available": np.nan,
    "categoryid": np.nan
})

item_metadata = pd.concat(
    [item_metadata, new_item_metadata],
    ignore_index=True
)

# 5. Extend category matrix with zero rows
zero_rows = csr_matrix(
    (
        len(missing_item_ids),
        category_matrix.shape[1]
    ),
    dtype=category_matrix.dtype
)

category_matrix = vstack(
    [category_matrix, zero_rows],
    format="csr"
)

# 6. Save updated metadata and category matrix
item_metadata.to_csv(
    metadata_path,
    index=False
)

save_npz(
    category_matrix_path,
    category_matrix
)

print("\nUpdated item metadata:", item_metadata.shape)
print("Updated category matrix:", category_matrix.shape)

# 7. Build user ID mapping
user_ids = np.sort(
    user_item_interactions["visitorid"].unique()
)

user_index_map = pd.Series(
    np.arange(len(user_ids), dtype=np.int32),
    index=user_ids
)

user_item_interactions["user_index"] = (
    user_item_interactions["visitorid"]
    .map(user_index_map)
    .astype(np.int32)
)

# 8. Build item ID mapping
item_index_map = item_metadata.set_index(
    "itemid"
)["row_index"]

user_item_interactions["item_index"] = (
    user_item_interactions["itemid"]
    .map(item_index_map)
)

missing_records = (
    user_item_interactions["item_index"].isnull().sum()
)

print("\nUnmapped interaction records:", missing_records)

if missing_records > 0:
    raise ValueError("Item mapping is still incomplete.")

user_item_interactions["item_index"] = (
    user_item_interactions["item_index"]
    .astype(np.int32)
)

# 9. Determine matrix dimensions
n_users = len(user_ids)
n_items = len(item_metadata)

print("\nMatrix dimensions:")
print("Users:", n_users)
print("Items:", n_items)

# 10. Build COO matrix
interaction_matrix = coo_matrix(
    (
        user_item_interactions[
            "interaction_score"
        ].to_numpy(dtype=np.float32),
        (
            user_item_interactions[
                "user_index"
            ].to_numpy(dtype=np.int32),

            user_item_interactions[
                "item_index"
            ].to_numpy(dtype=np.int32)
        )
    ),
    shape=(n_users, n_items),
    dtype=np.float32
)

# Convert COO to CSR
interaction_matrix = interaction_matrix.tocsr()

# 11. Analyze sparse matrix
total_elements = (
    interaction_matrix.shape[0]
    * interaction_matrix.shape[1]
)

density = (
    interaction_matrix.nnz / total_elements * 100
)

sparse_memory = (
    interaction_matrix.data.nbytes
    + interaction_matrix.indices.nbytes
    + interaction_matrix.indptr.nbytes
) / (1024 ** 2)

dense_memory = (
    total_elements * 4
) / (1024 ** 3)

print("\nSparse Matrix Analysis:")
print("Matrix shape:", interaction_matrix.shape)
print("Non-zero elements:", interaction_matrix.nnz)
print("Matrix density (%):", density)
print("Sparse memory (MB):", sparse_memory)
print("Dense memory (GB):", dense_memory)

# 12. Save interaction matrix and user mapping
save_npz(
    output_dir / "user_item_matrix.npz",
    interaction_matrix
)

user_id_mapping = pd.DataFrame({
    "user_index": np.arange(n_users, dtype=np.int32),
    "visitorid": user_ids
})

user_id_mapping.to_csv(
    output_dir / "user_id_mapping.csv",
    index=False
)

print("\nFeature files saved successfully!")
print("User-Item Matrix:", interaction_matrix.shape)
print("User mapping:", len(user_id_mapping))
print("Step 4 completed!")
