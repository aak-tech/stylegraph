"""Attribute prediction heads on top of frozen image embeddings.

One multinomial logistic-regression head per attribute (category, color,
pattern). With CLIP embeddings, a linear probe is the standard strong
baseline; a torch MLP head is a drop-in upgrade documented in the README.
Frozen backbone + trained head = 'fine-tune a lightweight head'."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


class AttributeHead:
    def __init__(self, attributes: list[str]):
        self.attributes = attributes
        self.models: dict[str, LogisticRegression] = {}
        self.metrics: dict[str, float] = {}

    def fit(self, embeddings: np.ndarray, labels: dict[str, list[str]]) -> dict[str, float]:
        for attr in self.attributes:
            y = np.asarray(labels[attr])
            strat = y if len(set(y)) > 1 and min(np.unique(y, return_counts=True)[1]) >= 2 else None
            X_tr, X_te, y_tr, y_te = train_test_split(
                embeddings, y, test_size=0.2, random_state=0, stratify=strat
            )
            clf = LogisticRegression(max_iter=2000, C=10.0)
            clf.fit(X_tr, y_tr)
            self.models[attr] = clf
            self.metrics[attr] = float(accuracy_score(y_te, clf.predict(X_te)))
        return self.metrics

    def predict(self, embeddings: np.ndarray) -> dict[str, list[str]]:
        return {attr: self.models[attr].predict(embeddings).tolist()
                for attr in self.attributes}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "AttributeHead":
        with open(path, "rb") as f:
            return pickle.load(f)
