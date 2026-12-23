import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SPLIT_DIR = PROCESSED_DIR / "splits"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

events = pd.read_csv(
    PROCESSED_DIR / "events_clean.csv"
)

print("Total events:", len(events))
print(events.head())

events["timestamp"] = pd.to_numeric(
    events["timestamp"], errors="raise"
)

events = events.sort_values("timestamp").reset_index(drop=True)

train_cutoff = events["timestamp"].quantile(0.8)
val_cutoff = events["timestamp"].quantile(0.9)

print("Train cutoff:",
      pd.to_datetime(train_cutoff, unit="ms", utc=True))

print("Validation cutoff:",
      pd.to_datetime(val_cutoff, unit="ms", utc=True))

train = events[
    events["timestamp"] <= train_cutoff
].copy()

val = events[
    (events["timestamp"] > train_cutoff) &
    (events["timestamp"] <= val_cutoff)
].copy()

test = events[
    events["timestamp"] > val_cutoff
].copy()

for name, df in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:
    print(f"\n{name} dataset:")
    print("Events:", len(df))
    print("Users:", df["visitorid"].nunique())
    print("Items:", df["itemid"].nunique())
    print(f"Ratio: {len(df) / len(events):.2%}")

assert len(train) + len(val) + len(test) == len(events)

assert train["timestamp"].max() < val["timestamp"].min()
assert val["timestamp"].max() < test["timestamp"].min()

train.to_csv(SPLIT_DIR / "train_events.csv", index=False)
val.to_csv(SPLIT_DIR / "val_events.csv", index=False)
test.to_csv(SPLIT_DIR / "test_events.csv", index=False)

print("\nDataset split completed successfully.")