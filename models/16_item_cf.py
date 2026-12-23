import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import csr_matrix, save_npz

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"

train = pd.read_csv(
    DATA_DIR / "train_events.csv",
    usecols=["visitorid", "itemid", "event"]
)

print("Training events:", len(train))

event_weights = {
    "view": 1,
    "addtocart": 3,
    "transaction": 5
}

train["weight"] = train["event"].map(event_weights)

assert train["weight"].notna().all()

print(train.head())

user_indices, user_ids = pd.factorize(
    train["visitorid"], sort=True
)

item_indices, item_ids = pd.factorize(
    train["itemid"], sort=True
)

print("\nNumber of users:", len(user_ids))
print("Number of items:", len(item_ids))

interaction_matrix = csr_matrix(
    (
        train["weight"].to_numpy(dtype=np.float32),
        (user_indices, item_indices)
    ),
    shape=(len(user_ids), len(item_ids))
)

print("\nInteraction matrix shape:",
      interaction_matrix.shape)

print("Non-zero elements:",
      interaction_matrix.nnz)

print("Sparsity:",
      1 - interaction_matrix.nnz /
      (len(user_ids) * len(item_ids)))

assert np.isclose(
    interaction_matrix.sum(),
    train["weight"].sum()
)

save_npz(
    DATA_DIR / "train_user_item_matrix.npz",
    interaction_matrix
)

np.save(
    DATA_DIR / "train_user_ids.npy",
    np.asarray(user_ids)
)

np.save(
    DATA_DIR / "train_item_ids.npy",
    np.asarray(item_ids)
)

print("\nTraining interaction matrix completed.")

from sklearn.preprocessing import normalize

item_vectors = interaction_matrix.T.tocsr()

item_vectors = normalize(
    item_vectors,
    norm="l2",
    axis=1
)

print("\nItem vector shape:", item_vectors.shape)

TOP_K = 50
BATCH_SIZE = 128

n_items = item_vectors.shape[0]
item_vectors_T = item_vectors.T.tocsr()

indices = np.empty(n_items * TOP_K, dtype=np.int32)
values = np.empty(n_items * TOP_K, dtype=np.float32)
indptr = np.zeros(n_items + 1, dtype=np.int32)

position = 0

for start in range(0, n_items, BATCH_SIZE):

    end = min(start + BATCH_SIZE, n_items)

    sim_batch = (
        item_vectors[start:end] @ item_vectors_T
    ).tocsr()

    for i in range(end - start):

        row = sim_batch.getrow(i)

        neighbors = row.indices
        scores = row.data

        mask = (neighbors != start + i) & (scores > 0)

        neighbors = neighbors[mask]
        scores = scores[mask]

        order = np.lexsort(
            (neighbors, -scores)
        )[:TOP_K]

        count = len(order)

        indices[position:position + count] = neighbors[order]
        values[position:position + count] = scores[order]

        position += count
        indptr[start + i + 1] = position

    if start % (BATCH_SIZE * 20) == 0 or end == n_items:
        print(f"Processed items: {end}/{n_items}", flush=True)

similarity_matrix = csr_matrix(
    (
        values[:position],
        indices[:position],
        indptr
    ),
    shape=(n_items, n_items)
)

similarity_matrix.sort_indices()

print("\nSimilarity matrix shape:",
      similarity_matrix.shape)

print("Stored similarities:",
      similarity_matrix.nnz)

assert similarity_matrix.diagonal().sum() == 0
assert np.diff(similarity_matrix.indptr).max() <= TOP_K
assert similarity_matrix.data.max() <= 1.00001

save_npz(
    DATA_DIR / "itemcf_similarity.npz",
    similarity_matrix
)

print("ItemCF similarity matrix saved.")

user_counts = np.diff(interaction_matrix.indptr)

user_index = np.flatnonzero(user_counts >= 5)[0]

user_history = interaction_matrix.getrow(user_index)

recommendation_scores = (
    user_history @ similarity_matrix
).tocsr()

candidate_indices = recommendation_scores.indices
candidate_scores = recommendation_scores.data

mask = ~np.isin(
    candidate_indices,
    user_history.indices
)

candidate_indices = candidate_indices[mask]
candidate_scores = candidate_scores[mask]

top_indices = np.lexsort(
    (candidate_indices, -candidate_scores)
)[:10]

recommendations = pd.DataFrame({
    "itemid": item_ids[candidate_indices[top_indices]],
    "score": candidate_scores[top_indices]
})

print("\nSelected user:", user_ids[user_index])

print("\nHistorical items:")
print(item_ids[user_history.indices])

print("\nTop 10 recommendations:")
print(recommendations.to_string(index=False))

