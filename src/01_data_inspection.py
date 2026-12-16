from pathlib import Path
import pandas as pd

# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Set the raw data directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Define dataset files
files = {
    "events": RAW_DATA_DIR / "events.csv",
    "category_tree": RAW_DATA_DIR / "category_tree.csv",
    "item_properties_part1": RAW_DATA_DIR / "item_properties_part1.csv",
    "item_properties_part2": RAW_DATA_DIR / "item_properties_part2.csv"
}

# Check whether all files exist
for name, file_path in files.items():
    print(f"\nDataset: {name}")

    if file_path.exists():
        size_mb = file_path.stat().st_size / (1024 ** 2)
        print(f"File size: {size_mb:.2f} MB")

        # Read only the first five rows
        df = pd.read_csv(file_path)

        print("Columns:", df.columns.tolist())
        print(df.head(5))
    else:
        print("File not found!")