from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Get project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate dataset
events_path = PROJECT_ROOT / "data" / "raw" / "events.csv"

# Read complete dataset
events = pd.read_csv(events_path)

# Create output directory
output_dir = PROJECT_ROOT / "results"
output_dir.mkdir(parents=True, exist_ok=True)

"""- parents=True:如果上级目录不存在,也一起创建。
- exist_ok=True:如果目录已经存在,不报错"""

event_types = ["view", "addtocart", "transaction"]

#用户行为分布
# Count different event types
event_counts = events["event"].value_counts()

# Keep event order consistent
event_counts = event_counts.reindex(event_types, fill_value=0)

# Create bar chart
plt.figure(figsize=(8, 5))
plt.bar(event_counts.index, event_counts.values)

plt.title("Distribution of User Events")
plt.xlabel("Event Type")
plt.ylabel("Number of Events")

plt.tight_layout()

# Save figure
plt.savefig(output_dir / "05_event_distribution.png", dpi=150)
plt.close()

#每日用户行为趋势
# Convert timestamp into datetime
event_time = pd.to_datetime(events["timestamp"], unit="ms")

# Group events by date and event type
daily_counts = events.groupby(
    [event_time.dt.floor("D"), "event"]
).size().unstack(fill_value=0)

# Ensure all event types are included
daily_counts = daily_counts.reindex(
    columns=event_types, fill_value=0
)

# Draw line chart
plt.figure(figsize=(12, 5))

for event in event_types:
    plt.plot(daily_counts.index, daily_counts[event], label=event)

plt.title("Daily User Event Trends")
plt.xlabel("Date")
plt.ylabel("Number of Events")
plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig(output_dir / "05_daily_event_trends.png", dpi=150)
plt.close()

#浏览量最高的top10
# Select view events
view_events = events[events["event"] == "view"]

# Count views for each item
top_items = view_events["itemid"].value_counts().head(10)

# Sort for horizontal bar chart
top_items = top_items.sort_values()

# Draw horizontal bar chart
plt.figure(figsize=(9, 6))

plt.barh(
    top_items.index.astype(str),
    top_items.values
)

plt.title("Top 10 Most Viewed Items")
plt.xlabel("Number of Views")
plt.ylabel("Item ID")

plt.tight_layout()
plt.savefig(output_dir / "05_top_viewed_items.png", dpi=150)
plt.close()

