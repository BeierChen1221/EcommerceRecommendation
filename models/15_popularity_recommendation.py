import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(
    DATA_DIR / "train_events.csv",
    usecols=["visitorid", "itemid", "event"]
)

print("Training events:", len(train))
print(train.head())

item_stats = (
    train.groupby(["itemid", "event"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        columns=["view", "addtocart", "transaction"],
        fill_value=0
    )
    .reset_index()
)

print("\nItem interaction statistics:")
print(item_stats.head())

item_stats["popularity_score"] = (
    item_stats["view"]
    + 3 * item_stats["addtocart"]
    + 5 * item_stats["transaction"]
)

print("\nPopularity scores:")
print(item_stats.head())

item_stats = item_stats.sort_values(
    by=["popularity_score", "itemid"],
    ascending=[False, True]
).reset_index(drop=True)

item_stats["rank"] = item_stats.index + 1

print("\nTop 10 popular items:")
print(item_stats.head(10).to_string(index=False))

total_interactions = item_stats[
    ["view", "addtocart", "transaction"]
].sum().sum()

assert total_interactions == len(train)
assert len(item_stats) == train["itemid"].nunique()

item_stats.to_csv(
    RESULTS_DIR / "popularity_ranking.csv",
    index=False
)

print("\nTotal ranked items:", len(item_stats))
print("Popularity recommendation completed.")