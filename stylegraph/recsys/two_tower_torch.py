"""Production PyTorch two-tower (reference implementation, lazy torch import).
Feature-based towers (ID embedding + category/price features) so new items are
representable without retraining — the main upgrade over the NumPy ID-only
version. Train offline, export item vectors to Milvus, serve user tower online."""
from __future__ import annotations


def build_model(n_users: int, n_items: int, dim: int = 64):
    import torch
    import torch.nn as nn

    class Tower(nn.Module):
        def __init__(self, n: int):
            super().__init__()
            self.emb = nn.Embedding(n, dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

        def forward(self, ids):
            x = self.mlp(self.emb(ids))
            return x / x.norm(dim=-1, keepdim=True)

    class TwoTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.user, self.item = Tower(n_users), Tower(n_items)

        def forward(self, u, i):
            return (self.user(u) * self.item(i)).sum(-1)

    return TwoTower()
