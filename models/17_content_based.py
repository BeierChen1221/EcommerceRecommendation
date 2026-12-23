import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import load_npz, csr_matrix, vstack, save_npz
from sklearn.preprocessing import normalize

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
SPLIT_DIR = DATA_DIR / "splits"

interaction_matrix = load_npz(
    SPLIT_DIR / "train_user_item_matrix.npz"
)

category_matrix = load_npz(
    DATA_DIR / "item_category_matrix.npz"
)

metadata = pd.read_csv(
    DATA_DIR / "item_metadata.csv"
)

user_ids = np.load(SPLIT_DIR / "train_user_ids.npy")
item_ids = np.load(SPLIT_DIR / "train_item_ids.npy")

print("Interaction matrix:", interaction_matrix.shape)
print("Category matrix:", category_matrix.shape)

item_lookup = metadata.set_index("itemid")["row_index"]

row_indices = (
    item_lookup.reindex(item_ids)
    .fillna(-1)
    .to_numpy(dtype=np.int64, copy=True)
)

missing_count = (row_indices == -1).sum()

empty_row = csr_matrix((1, category_matrix.shape[1]))

extended_matrix = vstack(
    [category_matrix, empty_row],
    format="csr"
)

row_indices[row_indices == -1] = category_matrix.shape[0]

aligned_features = extended_matrix[row_indices].tocsr()

assert aligned_features.shape[0] == interaction_matrix.shape[1]

print("\nAligned feature shape:", aligned_features.shape)
print("Items missing from metadata:", missing_count)

save_npz(
    SPLIT_DIR / "train_item_category_matrix.npz",
    aligned_features
)

user_id = 64

user_index = np.flatnonzero(user_ids == user_id)[0]

user_history = interaction_matrix.getrow(user_index)

user_profile = user_history @ aligned_features

user_profile = normalize(
    user_profile,
    norm="l2"
)

print("\nSelected user:", user_id)
print("User profile shape:", user_profile.shape)
print("Non-zero preferences:", user_profile.nnz)

recommendation_scores = (
    user_profile @ aligned_features.T
).tocsr()

candidate_indices = recommendation_scores.indices
candidate_scores = recommendation_scores.data

mask = (
    ~np.isin(candidate_indices, user_history.indices)
    & (candidate_scores > 0)
)

candidate_indices = candidate_indices[mask]
candidate_scores = candidate_scores[mask]

print("\nCandidate items:", len(candidate_indices))

popularity = pd.read_csv(
    BASE_DIR / "results" / "popularity_ranking.csv"
)

popularity_scores = (
    popularity.set_index("itemid")["popularity_score"]
    .reindex(item_ids)
    .to_numpy()
)

assert not np.isnan(popularity_scores).any()

top_indices = np.lexsort((
    item_ids[candidate_indices],
    -popularity_scores[candidate_indices],
    -candidate_scores
))[:10]

recommendations = pd.DataFrame({
    "itemid": item_ids[candidate_indices[top_indices]],
    "score": candidate_scores[top_indices]
})

recommendations = recommendations.merge(
    metadata[["itemid", "categoryid"]],
    on="itemid",
    how="left"
)

print("\nTop 10 content-based recommendations:")
print(recommendations.to_string(index=False))

print("\nContent-based recommendation completed.")

