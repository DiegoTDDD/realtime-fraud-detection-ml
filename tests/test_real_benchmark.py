"""The real-data benchmark's rules, on small hand-made inputs (no download)."""

import numpy as np
import pandas as pd
import pytest

from training import real_benchmark as rb


def raw_frame(n=40):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({f"V{i}": rng.normal(size=n) for i in range(1, 29)})
    frame["Time"] = np.arange(n) * 3_600.0
    frame["Amount"] = np.linspace(0, 99, n)
    frame["Class"] = pd.Categorical(["1" if i % 10 == 0 else "0" for i in range(n)])
    return frame


def test_features_add_log_amount_and_hour_of_day():
    data = rb.build_features(raw_frame())
    assert list(data.columns[: len(rb.FEATURES)]) == rb.FEATURES
    assert data["hour"].tolist()[:3] == [0.0, 1.0, 2.0]
    assert data.loc[25, "hour"] == 1.0  # 25 h after the first transaction
    assert data["log_amount"].iloc[0] == 0.0
    assert data["label"].sum() == 4


def test_threshold_is_the_highest_recall_that_keeps_the_precision_floor():
    y = np.array([0, 0, 1, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    # at 0.3 precision is 3/4, at 0.8 it is 2/2
    assert rb.threshold_at_precision(y, scores, min_precision=0.75) == 0.3
    assert rb.threshold_at_precision(y, scores, min_precision=0.80) == 0.8


def test_no_threshold_reaching_the_floor_is_an_error():
    with pytest.raises(ValueError):
        rb.threshold_at_precision(np.array([0, 1]), np.array([0.9, 0.1]), min_precision=0.99)


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.1).astype(int)
    scores = y * 0.5 + rng.random(500)
    low, high = rb.bootstrap_pr_auc(y, scores, rounds=200)
    from sklearn.metrics import average_precision_score

    assert low < average_precision_score(y, scores) < high


def test_a_file_with_another_checksum_is_refused(tmp_path):
    path = tmp_path / "data.parquet"
    path.write_bytes(b"not the dataset")
    with pytest.raises(ValueError, match="sha256"):
        rb.download(path)


def test_committed_results_follow_the_stated_policy():
    results = rb.json.loads(rb.RESULTS_PATH.read_text(encoding="utf-8"))
    assert results["data_sha256"] == rb.DATA_SHA256
    assert results["min_precision_on_validation"] == rb.MIN_PRECISION
    for model in results["models"]:
        assert model["frauds_caught"] + model["false_alarms"] == model["alerts"]
        low, high = model["pr_auc_95ci"]
        assert low <= model["pr_auc"] <= high


def test_run_writes_results_and_curve_from_the_downloaded_file(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    n = 3_000
    frame = raw_frame(n)
    label = (rng.random(n) < 0.05).astype(int)
    frame["V1"] = label * 4 + rng.normal(size=n)
    frame["Class"] = pd.Categorical(label.astype(str))
    source = tmp_path / "ulb.parquet"
    frame.to_parquet(source)
    monkeypatch.setattr(rb, "download", lambda: source)
    monkeypatch.setattr(rb, "RESULTS_PATH", tmp_path / "real_benchmark.json")
    monkeypatch.setattr(rb, "CURVE_PATH", tmp_path / "real_pr_curve.png")
    monkeypatch.setattr(rb, "BOOTSTRAP_ROUNDS", 50)

    results = rb.run()

    assert (tmp_path / "real_pr_curve.png").stat().st_size > 0
    assert rb.json.loads((tmp_path / "real_benchmark.json").read_text()) == results
    assert sum(results["rows"].values()) == n
    for model in results["models"]:
        assert model["precision"] >= 0.5 and model["recall"] > 0.5
