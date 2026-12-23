import importlib
import pandas as pd
import numpy as np

from pathlib import Path

hybrid = importlib.import_module(
    "18_hybrid_recommendation"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"
RESULTS_DIR = BASE_DIR / "results"

val = pd.read_csv(DATA_DIR / "val_events.csv")
test = pd.read_csv(DATA_DIR / "test_events.csv")

TOP_K = 10
SAMPLE_SIZE = 1000
RANDOM_SEED = 42


def build_ground_truth(events):

    warm = events[
        events["visitorid"].isin(hybrid.user_ids)
    ]

    known = warm[
        warm["itemid"].isin(hybrid.item_ids)
    ]

    targets = {}

    for user_id, group in known.groupby("visitorid"):

        user_index = np.searchsorted(
            hybrid.user_ids, user_id
        )

        history = hybrid.interaction_matrix.getrow(
            user_index
        )

        seen = set(hybrid.item_ids[history.indices])

        relevant = set(group["itemid"]) - seen

        if relevant:
            targets[user_id] = relevant

    print("Total future users:", events["visitorid"].nunique())
    print("Warm users:", warm["visitorid"].nunique())
    print("Eligible evaluation users:", len(targets))

    return targets


def sample_users(targets):

    users = np.array(sorted(targets.keys()))

    if len(users) <= SAMPLE_SIZE:
        return users

    rng = np.random.default_rng(RANDOM_SEED)

    return rng.choice(
        users,
        size=SAMPLE_SIZE,
        replace=False
    )

def calculate_metrics(recommended, relevant, k):

    hits = np.array([
        int(item in relevant)
        for item in recommended[:k]
    ])

    precision = hits.sum() / k
    recall = hits.sum() / len(relevant)

    discounts = 1 / np.log2(
        np.arange(2, len(hits) + 2)
    )

    dcg = np.sum(hits * discounts)

    ideal_length = min(len(relevant), k)

    idcg = np.sum(
        1 / np.log2(
            np.arange(2, ideal_length + 2)
        )
    )

    ndcg = dcg / idcg if idcg > 0 else 0

    hit_rate = int(hits.sum() > 0)

    return precision, recall, ndcg, hit_rate


def recommend_popularity(user_id, top_k=10):

    user_index = np.searchsorted(
        hybrid.user_ids, user_id
    )

    history = hybrid.interaction_matrix.getrow(
        user_index
    )

    seen = set(history.indices)

    recommended = []

    for idx in hybrid.popularity_order:

        if idx not in seen:
            recommended.append(hybrid.item_ids[idx])

        if len(recommended) >= top_k:
            break

    return recommended


def evaluate(model_name, targets, users, alpha=None):

    results = []

    for user_id in users:

        if model_name == "Popularity":

            recommended = recommend_popularity(
                user_id, TOP_K
            )

        else:

            recommended = hybrid.recommend(
                user_id,
                alpha=alpha,
                top_k=TOP_K
            )["itemid"].tolist()

        metrics = calculate_metrics(
            recommended,
            targets[user_id],
            TOP_K
        )

        results.append(metrics)

    if not results:
        raise ValueError("No eligible evaluation users.")

    averages = np.mean(results, axis=0)

    return {
        "model": model_name,
        "alpha": alpha,
        "precision": averages[0],
        "recall": averages[1],
        "ndcg": averages[2],
        "hit_rate": averages[3]
    }


print("\nValidation dataset:")

val_targets = build_ground_truth(val)
val_users = sample_users(val_targets)

print("Sampled validation users:", len(val_users))

validation_results = []

for alpha in [0.25, 0.5, 0.7, 0.85]:

    result = evaluate(
        "Hybrid",
        val_targets,
        val_users,
        alpha=alpha
    )

    validation_results.append(result)

    print("Alpha:", alpha,
          "NDCG:", result["ndcg"], flush=True)

validation_df = pd.DataFrame(validation_results)

best_alpha = validation_df.loc[
    validation_df["ndcg"].idxmax(),
    "alpha"
]

print("\nValidation results:")
print(validation_df.to_string(index=False))

print("\nBest alpha:", best_alpha)

validation_df.to_csv(
    RESULTS_DIR / "hybrid_validation.csv",
    index=False
)



print("\nTest dataset:")

test_targets = build_ground_truth(test)
test_users = sample_users(test_targets)

print("Sampled test users:", len(test_users))

test_results = []

models = [
    ("Popularity", None),
    ("ItemCF", 1.0),
    ("Content-Based", 0.0),
    ("Hybrid", best_alpha)
]

for model_name, alpha in models:

    result = evaluate(
        model_name,
        test_targets,
        test_users,
        alpha=alpha
    )

    test_results.append(result)

    print(model_name, "evaluation completed.", flush=True)

results_df = pd.DataFrame(test_results)

print("\nFinal evaluation results:")
print(results_df.round(6).to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "model_evaluation.csv",
    index=False
)



