import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz
from torch import nn

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"
RESULTS_DIR = BASE_DIR / "results"
SEED = 42


class NeuralCF(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim=32):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.output = nn.Linear(embedding_dim + 32, 1)

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def forward(self, users, items):
        user_vec = self.user_embedding(users)
        item_vec = self.item_embedding(items)

        gmf = user_vec * item_vec
        mlp = self.mlp(torch.cat([user_vec, item_vec], dim=1))

        return self.output(torch.cat([gmf, mlp], dim=1)).squeeze(1)


def load_training_data():
    matrix = load_npz(DATA_DIR / "train_user_item_matrix.npz").tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()

    user_ids = np.load(DATA_DIR / "train_user_ids.npy")
    item_ids = np.load(DATA_DIR / "train_item_ids.npy")

    assert matrix.shape == (len(user_ids), len(item_ids))
    assert matrix.nnz > 0
    assert np.all(matrix.data > 0)
    assert np.all(np.diff(user_ids) > 0)
    assert np.all(np.diff(item_ids) > 0)

    return matrix


def positive_pairs(matrix):
    users = np.repeat(
        np.arange(matrix.shape[0], dtype=np.int64),
        np.diff(matrix.indptr)
    )
    items = matrix.indices.astype(np.int64)
    keys = users * matrix.shape[1] + items

    assert np.all(keys[1:] > keys[:-1])
    return users, items, keys


def sample_negatives(users, n_items, positive_keys, rng):
    items = rng.integers(0, n_items, size=len(users), dtype=np.int64)

    while True:
        keys = users * n_items + items
        positions = np.searchsorted(positive_keys, keys)
        positions = np.minimum(positions, len(positive_keys) - 1)
        invalid = positive_keys[positions] == keys

        if not invalid.any():
            return items

        items[invalid] = rng.integers(
            0, n_items, size=invalid.sum(), dtype=np.int64
        )


def train_model(args):
    if args.epochs < 1 or args.batch_size < 1 or args.negatives < 1:
        raise ValueError("Epochs, batch size and negatives must be positive.")

    if args.cpu or (args.smoke and not torch.cuda.is_available()):
        device = torch.device("cpu")
        torch.set_num_threads(4)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise RuntimeError(
            "CUDA is unavailable. Check the Python environment, or use "
            "--smoke for a CPU smoke test."
        )

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)

    matrix = load_training_data()
    n_users, n_items = matrix.shape

    if np.diff(matrix.indptr).max() >= n_items:
        raise ValueError("A user has no remaining negative candidate.")

    pos_users, pos_items, positive_keys = positive_pairs(matrix)
    print("Device:", device, flush=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Users:", n_users, "Items:", n_items, flush=True)
    print("Positive pairs:", len(pos_users), flush=True)

    if args.smoke:
        print("Smoke test: two batches, no checkpoint will be saved.", flush=True)

    model = NeuralCF(n_users, n_items, args.embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    epochs = 1 if args.smoke else args.epochs
    batch_size = min(args.batch_size, 1024) if args.smoke else args.batch_size
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(pos_users))
        if args.smoke:
            order = order[:2 * batch_size]

        total_loss = 0.0
        total_examples = 0
        n_batches = (len(order) + batch_size - 1) // batch_size

        for batch_no, start in enumerate(range(0, len(order), batch_size), 1):
            rows = order[start:start + batch_size]
            u_pos = pos_users[rows]
            i_pos = pos_items[rows]

            u_neg = np.repeat(u_pos, args.negatives)
            i_neg = sample_negatives(u_neg, n_items, positive_keys, rng)

            users = np.concatenate([u_pos, u_neg])
            items = np.concatenate([i_pos, i_neg])
            labels = np.concatenate([
                np.ones(len(u_pos), dtype=np.float32),
                np.zeros(len(u_neg), dtype=np.float32)
            ])

            users = torch.from_numpy(users).to(device)
            items = torch.from_numpy(items).to(device)
            labels = torch.from_numpy(labels).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(users, items)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss.")

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            total_examples += len(labels)

            if batch_no == 1 or batch_no % 50 == 0 or batch_no == n_batches:
                print(
                    f"Epoch {epoch}/{epochs} | Batch {batch_no}/{n_batches} | "
                    f"Mean loss: {total_loss / total_examples:.6f}", flush=True
                )

        mean_loss = total_loss / total_examples
        history.append({"epoch": epoch, "loss": mean_loss})
        print(f"Epoch {epoch} completed. Loss: {mean_loss:.6f}", flush=True)

    if args.smoke:
        print("Smoke test completed successfully.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "n_users": n_users,
        "n_items": n_items,
        "embedding_dim": args.embedding_dim,
        "epochs": epochs,
        "negatives": args.negatives,
        "seed": SEED
    }
    torch.save(checkpoint, DATA_DIR / "neural_cf.pt")
    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "neural_cf_training_loss.csv", index=False
    )
    print("NeuralCF training completed. Checkpoint and loss history saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--negatives", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    train_model(parser.parse_args())
