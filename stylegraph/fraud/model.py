"""Gradient-boosted fraud classifier + risk scoring service logic."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from stylegraph.fraud.features import FRAUD_FEATURES


class FraudModel:
    def __init__(self):
        self.model = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                    num_leaves=31, min_child_samples=5,
                                    class_weight="balanced", verbose=-1)
        self.metrics: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> dict[str, float]:
        X, y = df[FRAUD_FEATURES], df["is_fraud"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                                  random_state=0, stratify=y)
        self.model.fit(X_tr, y_tr)
        p, r, f1, _ = precision_recall_fscore_support(
            y_te, self.model.predict(X_te), average="binary", zero_division=0)
        self.metrics = {"precision": float(p), "recall": float(r), "f1": float(f1)}
        return self.metrics

    def risk_scores(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[FRAUD_FEATURES])[:, 1]

    def score_map(self, df: pd.DataFrame) -> dict[str, float]:
        return dict(zip(df["item_id"], map(float, self.risk_scores(df))))
