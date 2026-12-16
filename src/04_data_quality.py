from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate the events dataset
events_path = PROJECT_ROOT / "data" / "raw" / "events.csv"

# Read the complete dataset
events = pd.read_csv(events_path)

#缺失值
print("Missing values:")
print(events.isnull().sum())

#重复记录
duplicate_count = events.duplicated().sum()

print("\nDuplicated records:", duplicate_count)

# Display duplicated records
duplicate_rows = events[
    events.duplicated(keep=False)
]

print("\nDuplicated record examples:")
print(duplicate_rows.head(20).to_string(index=False))

#event是否存在非法值
valid_events = ["view", "addtocart", "transaction"]

invalid_events = events[~events["event"].isin(valid_events)]

print("\nInvalid event records:", len(invalid_events))

#检查时间范围
event_time = pd.to_datetime(events["timestamp"], unit="ms")

print("\nEarliest event:", event_time.min())
print("Latest event:", event_time.max())

#检查不同event的transactionid缺失情况
# Check transaction ID consistency

transaction_events = events[events["event"] == "transaction"]

non_transaction_events = events[events["event"] != "transaction"]

print("Transactions without ID:",
      transaction_events["transactionid"].isnull().sum())

print("Non-transactions with ID:",
      non_transaction_events["transactionid"].notnull().sum())