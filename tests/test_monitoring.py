import numpy as np

from stylegraph.monitoring.drift import drift_report, embedding_centroid_drift, psi


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert psi(a, b) < 0.05


def test_psi_flags_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 5000), rng.normal(1.5, 1, 5000)) > 0.25


def test_drift_report_recommends_retrain():
    rng = np.random.default_rng(0)
    ref = {"price": rng.normal(50, 10, 2000)}
    cur = {"price": rng.normal(90, 10, 2000)}
    r = drift_report(ref, cur)
    assert r["features"]["price"]["alert"] and r["retrain_recommended"]


def test_embedding_drift_zero_for_identical():
    e = np.random.default_rng(0).normal(0, 1, (100, 16))
    assert embedding_centroid_drift(e, e) < 1e-9
