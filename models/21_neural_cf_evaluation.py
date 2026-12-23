import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz

NeuralCF = importlib.import_module("20_neural_cf").NeuralCF
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"
RESULTS_DIR = BASE_DIR / "results"
TOP_K = 10
SAMPLE_SIZE = 1000
RANDOM_SEED = 42


def build_ground_truth(events, matrix, user_ids, item_ids):
    # Match the eligibility rules in 19_evaluation.py.
    warm = events[events["visitorid"].isin(user_ids)]
    known = warm[warm["itemid"].isin(item_ids)]
    targets = {}

    for user_id, group in known.groupby("visitorid"):
        user_index = np.searchsorted(user_ids, user_id)
        history = matrix.getrow(user_index)
        seen = set(item_ids[history.indices])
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
    return rng.choice(users, size=SAMPLE_SIZE, replace=False)


def calculate_metrics(recommended, relevant, k):
    hits = np.array([int(item in relevant) for item in recommended[:k]])
    precision = hits.sum() / k
    recall = hits.sum() / len(relevant)
    dcg = np.sum(hits / np.log2(np.arange(2, len(hits) + 2)))
    ideal_length = min(len(relevant), k)
    idcg = np.sum(1 / np.log2(np.arange(2, ideal_length + 2)))
    ndcg = dcg / idcg if idcg > 0 else 0
    hit_rate = int(hits.sum() > 0)
    return precision, recall, ndcg, hit_rate


@torch.inference_mode()
def recommend(model, user_index, history, all_items, item_ids, batch_size):
    # Score the complete training catalog in chunks, not sampled negatives.
    scores = torch.empty(len(item_ids), device=all_items.device)

    for start in range(0, len(item_ids), batch_size):
        end = min(start + batch_size, len(item_ids))
        items = all_items[start:end]
        users = torch.full_like(items, user_index)
        scores[start:end] = model(users, items)

    if not torch.isfinite(scores).all().item():
        raise RuntimeError("Non-finite recommendation scores.")

    seen = torch.as_tensor(
        history.indices.astype(np.int64), device=all_items.device
    )
    scores[seen] = -torch.inf
    k = min(TOP_K, len(item_ids) - len(history.indices))
    if k == 0:
        return np.array([], dtype=item_ids.dtype)

    top_scores = torch.topk(scores, k).values
    threshold = top_scores[-1]
    candidates = torch.nonzero(scores >= threshold).flatten()
    candidate_scores = scores[candidates].cpu().numpy()
    candidates = candidates.cpu().numpy()
    order = np.lexsort((item_ids[candidates], -candidate_scores))[:k]
    return item_ids[candidates[order]]


def evaluate(args):
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if args.cpu or (args.smoke and not torch.cuda.is_available()):
        device = torch.device("cpu")
        torch.set_num_threads(4)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise RuntimeError("CUDA unavailable. Check the Python environment.")

    matrix = load_npz(DATA_DIR / "train_user_item_matrix.npz").tocsr()
    user_ids = np.load(DATA_DIR / "train_user_ids.npy")
    item_ids = np.load(DATA_DIR / "train_item_ids.npy")
    checkpoint_path = DATA_DIR / "neural_cf.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError("Train 20_neural_cf.py before evaluation.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert matrix.shape == (len(user_ids), len(item_ids))
    assert matrix.shape == (checkpoint["n_users"], checkpoint["n_items"])
    assert np.all(np.diff(user_ids) > 0)
    assert np.all(np.diff(item_ids) > 0)

    model = NeuralCF(
        checkpoint["n_users"], checkpoint["n_items"], checkpoint["embedding_dim"]
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    events = pd.read_csv(
        DATA_DIR / f"{args.split}_events.csv", usecols=["visitorid", "itemid"]
    )
    targets = build_ground_truth(events, matrix, user_ids, item_ids)
    users = sample_users(targets)

    if args.smoke:
        users = users[:5]
        print("Smoke test: at most five users; results will not be saved.")

    if not len(users):
        raise ValueError("No eligible evaluation users.")

    print("Device:", device)
    print("Evaluation split:", args.split)
    print("Sampled evaluation users:", len(users), flush=True)
    all_items = torch.arange(len(item_ids), device=device, dtype=torch.long)

    metrics = []
    for i, user_id in enumerate(users, 1):
        user_index = int(np.searchsorted(user_ids, user_id))
        history = matrix.getrow(user_index)
        recommended = recommend(
            model, user_index, history, all_items, item_ids, args.batch_size
        )
        metrics.append(calculate_metrics(recommended, targets[user_id], TOP_K))

        if i == 1 or i % 50 == 0 or i == len(users):
            print(f"Evaluated users: {i}/{len(users)}", flush=True)

    averages = np.mean(metrics, axis=0)
    result = pd.DataFrame([{
        "model": "NeuralCF",
        "alpha": np.nan,
        "precision": averages[0],
        "recall": averages[1],
        "ndcg": averages[2],
        "hit_rate": averages[3]
    }])

    print("\nNeuralCF results:")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    if args.smoke:
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.split == "val":
        result.to_csv(RESULTS_DIR / "neural_cf_validation.csv", index=False)
        return

    old_result = RESULTS_DIR / "model_evaluation.csv"
    if old_result.exists():
        previous = pd.read_csv(old_result)
        previous = previous[previous["model"] != "NeuralCF"]
        comparison = pd.concat([previous, result], ignore_index=True)
    else:
        print("Previous results unavailable; saving NeuralCF results alone.")
        comparison = result

    print("\nModel comparison:")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    comparison.to_csv(RESULTS_DIR / "neural_cf_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    evaluate(parser.parse_args())
