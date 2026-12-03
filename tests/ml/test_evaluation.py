import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.evaluation import evaluate


def test_evaluation_uses_index_ids_and_requires_validation_artifacts(tmp_path: Path, monkeypatch):
    root = tmp_path
    dataset_dir = root / "data" / "datasets" / "final"
    checkpoint_dir = root / "models" / "checkpoints"
    calibration_dir = root / "models" / "calibration"
    dataset_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    monkeypatch.setattr(evaluate, "ROOT", root)

    with (dataset_dir / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["event_id", "split"])
        writer.writeheader()
        writer.writerows([
            {"event_id": "event-a", "split": "test"},
            {"event_id": "event-b", "split": "test"},
            {"event_id": "event-c", "split": "train"},
        ])

    probabilities = np.full((2, 5, 3, 1, 1), 0.8, dtype=np.float64)
    targets = np.ones_like(probabilities)
    np.savez_compressed(dataset_dir / "test_predictions.npz", probabilities=probabilities, targets=targets)
    (checkpoint_dir / "thresholds.json").write_text(json.dumps({
        "per_horizon_thresholds": {
            hazard: {horizon: 0.5 for horizon in evaluate.HORIZONS}
            for hazard in evaluate.HAZARDS
        },
    }), encoding="utf-8")
    (calibration_dir / "calibration_params.json").write_text(json.dumps({
        "models": {hazard: {"slope": 1.0, "intercept": 0.0} for hazard in evaluate.HAZARDS},
    }), encoding="utf-8")

    evaluate.evaluate_test_split()

    report = json.loads((root / "reports" / "test_metrics.json").read_text(encoding="utf-8"))
    assert report["test_event_ids"] == ["event-a", "event-b"]
    assert report["test_samples"] == 2


def test_metrics_does_not_invent_pr_auc_for_single_class():
    metrics = evaluate.compute_metrics(np.array([0.2, 0.4]), np.array([0, 0]), 0.5)

    assert metrics["pr_auc"] is None


def test_evaluation_threshold_must_be_present_and_valid():
    with pytest.raises(ValueError, match="threshold must"):
        evaluate.compute_metrics(np.array([0.2]), np.array([0]), float("nan"))
