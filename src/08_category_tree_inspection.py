from pathlib import Path
import pandas as pd


# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate category tree dataset
category_path = PROJECT_ROOT / "data" / "raw" / "category_tree.csv"

# Read category tree
category_tree = pd.read_csv(category_path)


# Display basic information
print("Dataset shape:", category_tree.shape)

print("\nColumns:")
print(category_tree.columns.tolist())

print("\nFirst 10 rows:")
print(category_tree.head(10).to_string(index=False))


# Check data types
print("\nData types:")
print(category_tree.dtypes)


# Check missing values
print("\nMissing values:")
print(category_tree.isnull().sum())


# Check unique categories
print("\nUnique category IDs:")
print(category_tree["categoryid"].nunique())


# Check duplicated categories
print("\nDuplicated category IDs:")
print(category_tree["categoryid"].duplicated().sum())


# Check root categories
print("\nRoot categories:")
print(category_tree["parentid"].isna().sum())


# Check whether parent IDs exist in the category tree
category_ids = set(
    category_tree["categoryid"].dropna().astype("int64")
)

parent_ids = set(
    category_tree["parentid"].dropna().astype("int64")
)

missing_parents = parent_ids - category_ids

print("\nParent IDs not found in category tree:")
print(len(missing_parents))