from pathlib import Path
import pandas as pd


# ==========================================
# 11. Item Category Integration
# ==========================================

# Locate project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ==========================================
# Step 1: Load processed item properties
# ==========================================

properties_path = (
    PROCESSED_DIR / "item_properties_asof_cutoff.csv"
)

item_properties = pd.read_csv(
    properties_path,
    dtype={
        "property": "string",
        "value": "string"
    }
)

print("Item properties loaded:", len(item_properties))


# ==========================================
# Step 2: Extract category information
# ==========================================

# Select category ID records
item_categories = item_properties[
    item_properties["property"] == "categoryid"
    #等价于item_properties[True],后面是个条件
].copy()

# Convert category values into numeric IDs
item_categories["categoryid"] = pd.to_numeric(
    item_categories["value"],
    errors="coerce"
).astype("Int64")
# 转换失败可能产生 NaN
# 而 Pandas 的可空整数 Int64 可以同时容纳整数和缺失值。


print("\n========== Item Category Summary ==========")

print("Category records:", len(item_categories))

print("Unique items:", item_categories["itemid"].nunique())

print(
    "Unique category IDs:",
    item_categories["categoryid"].nunique()
)


# ==========================================
# Step 3: Load category tree
# ==========================================

category_tree_path = RAW_DATA_DIR / "category_tree.csv"

category_tree = pd.read_csv(category_tree_path)

# Convert category IDs to compatible types
category_tree["categoryid"] = pd.to_numeric(
    category_tree["categoryid"],
    errors="coerce"
).astype("Int64")

category_tree["parentid"] = pd.to_numeric(
    category_tree["parentid"],
    errors="coerce"
).astype("Int64")


# Check category tree integrity
if category_tree["categoryid"].isna().any():
    raise ValueError("Missing category IDs in category tree.")

if category_tree["categoryid"].duplicated().any():
    raise ValueError("Duplicate category IDs in category tree.")


# ==========================================
# Step 4: Merge item categories with category tree
# ==========================================

merged_categories = item_categories.merge(
    category_tree,
    on="categoryid",
    how="left",
    indicator=True,
    validate="many_to_one"
)

# Rename merge indicator
merged_categories = merged_categories.rename(
    columns={"_merge": "category_tree_match"}
)


# ==========================================
# Step 5: Identify category types
# ==========================================

# Invalid category IDs
merged_categories["is_invalid_category_id"] = (
    merged_categories["categoryid"].isna()
)

# Valid category IDs not found in category tree
merged_categories["is_unknown_category"] = (
    merged_categories["categoryid"].notna() &
    (merged_categories["category_tree_match"] 
     == "left_only")
)

# Categories that exist but have no parent
merged_categories["is_root_category"] = (
    (merged_categories["category_tree_match"] 
     == "both") &
    merged_categories["parentid"].isna()
)

# Categories with a parent category
merged_categories["has_parent_category"] = (
    (merged_categories["category_tree_match"] 
     == "both") &
    merged_categories["parentid"].notna()
)


# ==========================================
# Step 6: Display matching results
# ==========================================

print("\n========== Category Tree Matching ==========")

print(
    "Invalid category records:",
    merged_categories["is_invalid_category_id"].sum()
)

print(
    "Unknown category records:",
    merged_categories["is_unknown_category"].sum()
)

print(
    "Unknown unique categories:",
    merged_categories.loc[
        merged_categories["is_unknown_category"],
        "categoryid"
    ].nunique()
)

print(
    "Root category records:",
    merged_categories["is_root_category"].sum()
)

print(
    "Root unique categories:",
    merged_categories.loc[
        merged_categories["is_root_category"],
        "categoryid"
    ].nunique()
)

print(
    "Categories with parents:",
    merged_categories["has_parent_category"].sum()
)

# Check category coverage
all_items = item_properties["itemid"].nunique()

categorized_items = item_categories["itemid"].nunique()

items_without_category = (
    all_items - categorized_items
)

print("\n========== Category Coverage ==========")

print("Total items:", all_items)

print("Items with category:", categorized_items)

print("Items without category:", items_without_category)

print(
    "Category coverage (%):",
    round(categorized_items / all_items * 100, 2)
)

# ==========================================
# Step 7: Display examples
# ==========================================
print("\nCategory examples:")

print(
    merged_categories[
        [
            "itemid",
            "categoryid",
            "parentid",
            "category_tree_match",
            "is_unknown_category",
            "is_root_category"
        ]
    ]
    .head(10)
    .to_string(index=False)
)

# ==========================================
# Step 8: Save enriched category data
# ==========================================

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    PROCESSED_DIR / "item_categories_enriched.csv"
)

merged_categories.to_csv(
    output_path,
    index=False
)

print("\nEnriched category data saved to:")
print(output_path)

print("\nUnknown category examples:")

print(
    merged_categories[
        merged_categories["is_unknown_category"]
    ][["itemid", "categoryid"]].head(10)
)


print("\nRoot category examples:")

print(
    merged_categories[
        merged_categories["is_root_category"]
    ][["itemid", "categoryid", "parentid"]].head(10)
)