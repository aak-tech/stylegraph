from data.ingest.quality_checks import run_checks


def test_sample_data_passes_all_checks(catalog, txn, sample_root):
    report = run_checks(catalog, txn, sample_root)
    failing = {k: v for k, v in report.items()
               if not k.startswith("_") and not v["passed"]}
    assert report["_all_passed"], failing


def test_detects_bad_prices(catalog, txn, sample_root):
    bad = catalog.copy()
    bad.loc[0, "price"] = -5
    report = run_checks(bad, txn, sample_root)
    assert not report["positive_prices"]["passed"]
