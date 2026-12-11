"""Drift detection.

PSI (population stability index) on tabular features:
  < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 significant -> retrain alert.
Embedding drift: cosine distance between reference and current centroid."""
from __future__ import annotations

import numpy as np

PSI_ALERT = 0.25
CENTROID_ALERT = 0.10


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / max(len(reference), 1)
    cur_pct = np.histogram(current, edges)[0] / max(len(current), 1)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def embedding_centroid_drift(reference: np.ndarray, current: np.ndarray) -> float:
    a, b = reference.mean(0), current.mean(0)
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float(1 - cos)


def drift_report(ref_features: dict[str, np.ndarray],
                 cur_features: dict[str, np.ndarray],
                 ref_emb: np.ndarray | None = None,
                 cur_emb: np.ndarray | None = None) -> dict:
    report = {"features": {}, "retrain_recommended": False}
    for name, ref in ref_features.items():
        val = psi(np.asarray(ref), np.asarray(cur_features[name]))
        report["features"][name] = {"psi": val, "alert": val > PSI_ALERT}
    if ref_emb is not None and cur_emb is not None:
        d = embedding_centroid_drift(ref_emb, cur_emb)
        report["embedding_centroid_drift"] = {"value": d, "alert": d > CENTROID_ALERT}
    alerts = [f["alert"] for f in report["features"].values()]
    if "embedding_centroid_drift" in report:
        alerts.append(report["embedding_centroid_drift"]["alert"])
    report["retrain_recommended"] = any(alerts)
    return report
