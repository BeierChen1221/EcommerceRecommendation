import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.preprocessing import normalize

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"

interaction_matrix = load_npz(
    DATA_DIR / "train_user_item_matrix.npz"
)

similarity_matrix = load_npz(
    DATA_DIR / "itemcf_similarity.npz"
)

item_features = load_npz(
    DATA_DIR / "train_item_category_matrix.npz"
)

user_ids = np.load(DATA_DIR / "train_user_ids.npy")
item_ids = np.load(DATA_DIR / "train_item_ids.npy")

popularity = pd.read_csv(
    BASE_DIR / "results" / "popularity_ranking.csv"
)

popularity_scores = (
    popularity.set_index("itemid")["popularity_score"]
    .reindex(item_ids)
    .to_numpy()
)

popularity_order = np.lexsort(
    (item_ids, -popularity_scores)
)


def prepare_scores(score_row, seen_items):

    indices = score_row.indices
    scores = score_row.data

    mask = (
        ~np.isin(indices, seen_items)
        & (scores > 0)
    )

    indices = indices[mask]
    scores = scores[mask]

    if len(scores) > 0:
        scores = scores / scores.max()

    return indices, scores


def recommend(user_id, alpha=0.7, top_k=10):

    assert 0 <= alpha <= 1

    user_index = np.searchsorted(user_ids, user_id)

    known_user = (
        user_index < len(user_ids)
        and user_ids[user_index] == user_id
    )

    if known_user:

        history = interaction_matrix.getrow(user_index)
        seen_items = history.indices

        # Collaborative filtering
        cf_row = history @ similarity_matrix

        # Content-based filtering
        profile = normalize(
            history @ item_features,
            norm="l2"
        )

        cb_row = profile @ item_features.T

        cf_indices, cf_scores = prepare_scores(
            cf_row, seen_items
        )

        cb_indices, cb_scores = prepare_scores(
            cb_row, seen_items
        )

        # Merge candidate items
        candidates = np.union1d(
            cf_indices, cb_indices
        )

        cf = np.zeros(len(candidates))
        cb = np.zeros(len(candidates))

        cf[np.searchsorted(candidates, cf_indices)] = cf_scores
        cb[np.searchsorted(candidates, cb_indices)] = cb_scores

        hybrid_scores = alpha * cf + (1 - alpha) * cb

        positive = hybrid_scores > 0

        candidates = candidates[positive]
        hybrid_scores = hybrid_scores[positive]

        order = np.lexsort((
            item_ids[candidates],
            -popularity_scores[candidates],
            -hybrid_scores
        ))[:top_k]

        selected = candidates[order].tolist()
        scores = hybrid_scores[order].tolist()

    else:

        seen_items = []
        selected = []
        scores = []

    # Popularity fallback
    excluded = set(seen_items) | set(selected)

    for idx in popularity_order:

        if len(selected) >= top_k:
            break

        if idx not in excluded:
            selected.append(int(idx))
            scores.append(0.0)
            excluded.add(int(idx))

    return pd.DataFrame({
        "itemid": item_ids[selected],
        "score": scores
    })


if __name__ == "__main__":

    print("\nItemCF recommendations:")
    print(recommend(64, alpha=1.0).to_string(index=False))

    print("\nContent-based recommendations:")
    print(recommend(64, alpha=0.0).to_string(index=False))

    print("\nHybrid recommendations:")
    print(recommend(64, alpha=0.7).to_string(index=False))

    print("\nCold-start recommendations:")
    print(recommend(-1).to_string(index=False))

    print("\nHybrid recommendation completed.")


