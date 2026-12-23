"""Diagnose retrieval and ranking on the original validation split."""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"
RESULTS_DIR = BASE_DIR / "results"
KS = (10, 50, 100, 200, 500)
SAMPLE_SIZE = 1000
SEED = 42


def build_targets(events, engine):
    warm = events[events["visitorid"].isin(engine.user_ids)]
    known = warm[warm["itemid"].isin(engine.item_ids)]
    targets = {}

    for user_id, group in known.groupby("visitorid"):
        index = int(np.searchsorted(engine.user_ids, user_id))
        history = engine.interaction_matrix.getrow(index)
        seen = set(engine.item_ids[history.indices])
        relevant = set(group["itemid"]) - seen
        if relevant:
            targets[int(user_id)] = relevant

    print("Validation users:", events["visitorid"].nunique())
    print("Warm users:", warm["visitorid"].nunique())
    print("Eligible users:", len(targets))
    return targets


def sample_users(targets):
    users = np.array(sorted(targets))
    if len(users) <= SAMPLE_SIZE:
        return users
    return np.random.default_rng(SEED).choice(
        users, SAMPLE_SIZE, replace=False
    )


def popularity(engine, seen_indices, k):
    seen = set(seen_indices)
    selected = []
    for index in engine.popularity_order:
        if index not in seen:
            selected.append(int(engine.item_ids[index]))
        if len(selected) >= k:
            break
    return selected


def metrics_at_k(recommended, relevant, k):
    hits = np.array(
        [int(item in relevant) for item in recommended[:k]], dtype=np.float64
    )
    dcg = np.sum(hits / np.log2(np.arange(2, len(hits) + 2)))
    ideal_length = min(k, len(relevant))
    idcg = np.sum(1 / np.log2(np.arange(2, ideal_length + 2)))
    return (
        hits.sum() / k,
        hits.sum() / len(relevant),
        dcg / idcg if idcg else 0.0,
        float(hits.sum() > 0)
    )


def main():
    engine = importlib.import_module("18_hybrid_recommendation")
    events = pd.read_csv(
        DATA_DIR / "val_events.csv",
        usecols=["visitorid", "itemid"]
    )
    targets = build_targets(events, engine)
    users = sample_users(targets)
    if not len(users):
        raise RuntimeError("No eligible validation users.")

    print("Sampled users:", len(users), flush=True)

    names = ("Popularity", "ItemCF", "Content-Based", "Hybrid")
    records = []
    union_recalls = []
    union_hits = []
    union_sizes = []
    group_sizes = {}

    for n, user_id in enumerate(users, 1):
        user_id = int(user_id)
        index = int(np.searchsorted(engine.user_ids, user_id))
        history = engine.interaction_matrix.getrow(index)
        relevant = targets[user_id]

        count = history.nnz
        group = "1" if count == 1 else ("2-4" if count < 5 else "5+")
        group_sizes[group] = group_sizes.get(group, 0) + 1
        seen_ids = set(engine.item_ids[history.indices])

        ranked = {
            "Popularity": popularity(engine, history.indices, max(KS)),
            "ItemCF": engine.recommend(user_id, alpha=1.0, top_k=max(KS))["itemid"].tolist(),
            "Content-Based": engine.recommend(user_id, alpha=0.0, top_k=max(KS))["itemid"].tolist(),
            "Hybrid": engine.recommend(user_id, alpha=0.5, top_k=max(KS))["itemid"].tolist()
        }

        for name in names:
            recommended = ranked[name]
            assert len(recommended) == len(set(recommended))
            assert not seen_ids.intersection(recommended)
            for k in KS:
                p, r, ndcg, hit = metrics_at_k(recommended, relevant, k)
                records.append({
                    "model": name, "history_group": group, "k": k,
                    "precision": p, "recall": r, "ndcg": ndcg, "hit_rate": hit
                })

        # A diagnostic only: maximum pool size is 1,500, not a ranked list.
        union = set(ranked["Popularity"]) | set(ranked["ItemCF"]) | set(ranked["Content-Based"])
        overlap = len(relevant.intersection(union))
        union_recalls.append(overlap / len(relevant))
        union_hits.append(int(overlap > 0))
        union_sizes.append(len(union))

        if n == 1 or n % 100 == 0 or n == len(users):
            print(f"Processed users: {n}/{len(users)}", flush=True)

    frame = pd.DataFrame(records)
    metrics = ["precision", "recall", "ndcg", "hit_rate"]
    summary = frame.groupby(["model", "k"], as_index=False)[metrics].mean()
    summary["users"] = len(users)
    summary["history_group"] = "all"

    cohorts = frame.groupby(["model", "history_group", "k"], as_index=False)[metrics].mean()
    cohorts["users"] = cohorts["history_group"].map(group_sizes)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([summary, cohorts], ignore_index=True).to_csv(
        RESULTS_DIR / "recall_diagnostics.csv", index=False
    )

    print("\nValidation Recall@K:")
    print(summary.pivot(index="model", columns="k", values="recall").to_string(float_format=lambda x: f"{x:.6f}"))

    print("\nValidation Hit Rate@K:")
    print(summary.pivot(index="model", columns="k", values="hit_rate").to_string(float_format=lambda x: f"{x:.6f}"))

    print("\nHybrid by training history length at K=10 and K=500:")
    print(cohorts[(cohorts["model"] == "Hybrid") & cohorts["k"].isin([10, 500])][
        ["history_group", "users", "k", "recall", "ndcg", "hit_rate"]
    ].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nThree-source union (unranked):")
    print(f"Mean candidate count: {np.mean(union_sizes):.1f}")
    print(f"Candidate recall: {np.mean(union_recalls):.6f}")
    print(f"Candidate hit rate: {np.mean(union_hits):.6f}")
    print("\nDiagnostic results saved to results/recall_diagnostics.csv")


if __name__ == "__main__":
    main()
