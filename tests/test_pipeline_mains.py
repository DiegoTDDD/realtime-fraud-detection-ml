"""The batch entry points end to end on a small run: generate, train, then monitor."""

import json

import generate_training_data
import monitor
import pandas as pd
import pytest
import train_model
from test_monitor import REFERENCE, window


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("training")
    patch = pytest.MonkeyPatch()
    patch.setattr(generate_training_data, "NUM_TRANSACTIONS", 20_000)
    patch.setattr(generate_training_data, "OUTPUT_PATH", str(folder / "raw.parquet"))
    generate_training_data.main()
    for name, file in [("DATA_PATH", "raw.parquet"), ("MODEL_PATH", "model.joblib"),
                       ("CARD_HOME_CITY_PATH", "home.json"), ("METRICS_PATH", "metrics.json"),
                       ("PR_CURVE_PATH", "pr.png"), ("REFERENCE_PATH", "reference.json")]:
        patch.setattr(train_model, name, folder / file)
    train_model.main()
    yield folder
    patch.undo()


def test_generation_writes_a_labelled_stream_with_some_fraud(trained):
    raw = pd.read_parquet(trained / "raw.parquet")
    assert len(raw) == 20_000
    assert 0 < raw["is_fraud"].mean() < 0.2
    assert pd.to_datetime(raw["timestamp"], format="ISO8601").is_monotonic_increasing


def test_training_writes_the_model_and_reports_test_metrics(trained):
    metrics = json.loads((trained / "metrics.json").read_text())
    assert metrics["split"].startswith("chronological 60/20/20")
    assert metrics["train_rows"] + metrics["validation_rows"] + metrics["test_rows"] == 20_000
    assert 0 <= metrics["precision"] <= 1 and 0 < metrics["pr_auc"] <= 1
    for file in ("model.joblib", "home.json", "reference.json", "pr.png"):
        assert (trained / file).exists()


def test_monitor_main_returns_0_for_a_healthy_window(tmp_path, monkeypatch):
    (tmp_path / "reference.json").write_text(json.dumps(REFERENCE))
    monkeypatch.setattr(monitor, "REFERENCE_PATH", tmp_path / "reference.json")
    monkeypatch.setattr(monitor, "load_window", lambda path, n: window())
    assert monitor.main(["--predictions", str(tmp_path)]) == 0


def test_monitor_main_returns_1_and_alerts_on_a_failing_window(tmp_path, monkeypatch):
    alerts = []
    (tmp_path / "reference.json").write_text(json.dumps(REFERENCE))
    monkeypatch.setattr(monitor, "REFERENCE_PATH", tmp_path / "reference.json")
    monkeypatch.setattr(monitor, "load_window", lambda path, n: window(miss_every=2))
    monkeypatch.setattr(monitor, "notify", lambda url, failures, summary: alerts.append(failures))
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.example/x")
    assert monitor.main(["--predictions", str(tmp_path)]) == 1
    assert alerts and any("recall" in f for f in alerts[0])
