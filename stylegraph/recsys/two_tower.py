"""Two-tower retrieval model (user tower / item tower -> dot product),
trained with sampled-softmax-style negatives, pure NumPy SGD.

Why NumPy: identical math to the torch version, zero heavy deps, trains the
sample data in <1s, and keeps CI light. `two_tower_torch.py` holds the
production PyTorch equivalent (feature-based towers, GPU). Item embeddings
are exported to the vector store so retrieval is an ANN lookup."""
from __future__ import annotations

import numpy as np
import pandas as pd


class TwoTowerModel:
    def __init__(self, dim: int = 32, lr: float = 0.05, n_negatives: int = 4,
                 epochs: int = 5, seed: int = 0):
        self.dim, self.lr, self.n_neg, self.epochs = dim, lr, n_negatives, epochs
        self.rng = np.random.default_rng(seed)
        self.user_index: dict[str, int] = {}
        self.item_index: dict[str, int] = {}
        self.U: np.ndarray | None = None  # user tower embeddings
        self.V: np.ndarray | None = None  # item tower embeddings

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def fit(self, txn: pd.DataFrame) -> list[float]:
        users = txn["user_id"].unique().tolist()
        items = txn["item_id"].unique().tolist()
        self.user_index = {u: i for i, u in enumerate(users)}
        self.item_index = {v: i for i, v in enumerate(items)}
        nu, ni = len(users), len(items)
        self.U = self.rng.normal(0, 0.1, (nu, self.dim))
        self.V = self.rng.normal(0, 0.1, (ni, self.dim))

        u_idx = txn["user_id"].map(self.user_index).to_numpy()
        i_idx = txn["item_id"].map(self.item_index).to_numpy()
        losses = []
        for _ in range(self.epochs):
            order = self.rng.permutation(len(u_idx))
            epoch_loss = 0.0
            for t in order:
                u, pos = u_idx[t], i_idx[t]
                negs = self.rng.integers(0, ni, self.n_neg)
                uv = self.U[u]
                # positive
                p = self._sigmoid(uv @ self.V[pos])
                g = (p - 1.0)
                epoch_loss += -np.log(p + 1e-9)
                gu = g * self.V[pos]
                self.V[pos] -= self.lr * g * uv
                # negatives
                for n in negs:
                    pn = self._sigmoid(uv @ self.V[n])
                    epoch_loss += -np.log(1 - pn + 1e-9)
                    gu += pn * self.V[n]
                    self.V[n] -= self.lr * pn * uv
                self.U[u] -= self.lr * gu
            losses.append(float(epoch_loss / len(order)))
        return losses

    def user_embedding(self, user_id: str) -> np.ndarray | None:
        idx = self.user_index.get(user_id)
        return None if idx is None else self.U[idx]

    def item_ids(self) -> list[str]:
        return list(self.item_index)

    def item_embeddings(self) -> np.ndarray:
        return self.V

    def retrieve(self, user_id: str, top_k: int = 50,
                 exclude: set[str] | None = None) -> list[tuple[str, float]]:
        uv = self.user_embedding(user_id)
        if uv is None:
            return []
        scores = self.V @ uv
        ids = self.item_ids()
        order = np.argsort(-scores)
        out = []
        for i in order:
            if exclude and ids[i] in exclude:
                continue
            out.append((ids[i], float(scores[i])))
            if len(out) == top_k:
                break
        return out
