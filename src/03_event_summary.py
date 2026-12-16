from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

events_path = PROJECT_ROOT/ "data" / "raw" / "events.csv"

events = pd.read_csv(events_path)

#数据规模
print("Dataset shape:", events.shape)

print("Unique visitors:", 
      events["visitorid"].nunique())
print("Unique items:", 
      events["itemid"].nunique())

#不同用户行为
event_counts = events["event"].value_counts()

print("\nEvent counts:", event_counts)

#行为比例
event_proportions = events["event"].value_counts(
    normalize=True
    ) * 100

print("\nEvent proportions(%):",
      event_proportions.round(2)
      )

#检查缺失值
print("\nMissing values:",
      events.isnull().sum())
