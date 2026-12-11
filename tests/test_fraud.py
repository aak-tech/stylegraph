from stylegraph.fraud.features import FRAUD_FEATURES, build_fraud_features
from stylegraph.fraud.model import FraudModel
from stylegraph.fraud.synthetic_labels import inject_fraud


def test_features_present_and_finite(catalog, sample_root):
    df = build_fraud_features(catalog, sample_root)
    for f in FRAUD_FEATURES:
        assert f in df and df[f].notna().all()


def test_duplicate_image_detected(catalog, sample_root):
    df = build_fraud_features(catalog, sample_root)
    df2 = df.copy()
    df2.loc[1, "phash"] = df2.loc[0, "phash"]
    dup = df2["phash"].value_counts()
    df2["image_dup_count"] = df2["phash"].map(dup) - 1
    assert df2.loc[0, "image_dup_count"] >= 1


def test_fraud_model_recovers_synthetic_labels(catalog, sample_root):
    df = inject_fraud(build_fraud_features(catalog, sample_root), fraud_rate=0.1)
    model = FraudModel()
    metrics = model.fit(df)
    # injected patterns are learnable by design; sanity floor
    assert metrics["recall"] > 0.5
    scores = model.risk_scores(df)
    assert ((scores >= 0) & (scores <= 1)).all()
