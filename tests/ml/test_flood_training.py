from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.preprocessing.clean import clean_frame
from ml.training.train import load_training_data, time_split, train


FEATURES = [
    "rainfall_24h",
    "rainfall_7d",
    "elevation",
    "drainage_score",
    "population_density",
    "historical_flood_count",
]


def _dataset(rows: int = 12) -> pd.DataFrame:
    frame = pd.DataFrame({feature: np.arange(rows, dtype=float) for feature in FEATURES})
    frame["issue_time"] = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    frame["target"] = [index % 2 for index in range(rows)]
    return frame


def test_clean_frame_does_not_replace_missing_observations():
    frame = _dataset(2)
    frame.loc[0, "elevation"] = np.nan
    cleaned = clean_frame(frame)
    assert pd.isna(cleaned.loc[0, "elevation"])


def test_training_rejects_duplicate_issue_times(tmp_path: Path):
    frame = _dataset()
    frame.loc[1, "issue_time"] = frame.loc[0, "issue_time"]
    path = tmp_path / "training.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate issue-time"):
        load_training_data(path, FEATURES)


def test_time_split_keeps_approximately_twenty_percent_for_testing():
    train_frame, test_frame = time_split(_dataset(12))

    assert len(train_frame) == 10
    assert len(test_frame) == 2
    assert train_frame["issue_time"].max() < test_frame["issue_time"].min()


def test_training_writes_proxy_metadata_and_model(tmp_path: Path):
    path = tmp_path / "training.csv"
    artifact = tmp_path / "model.joblib"
    _dataset().to_csv(path, index=False)

    result = train(path, FEATURES, "classification", artifact)

    assert artifact.exists()
    assert result["train_rows"] == 10
    assert result["test_rows"] == 2


def test_random_forest_regression_accepts_continuous_user_targets(tmp_path: Path):
    frame = _dataset()
    frame["target"] = np.linspace(0.0, 1.0, len(frame))
    path = tmp_path / "regression.csv"
    artifact = tmp_path / "regression-model.joblib"
    frame.to_csv(path, index=False)

    result = train(path, FEATURES, "regression", artifact)

    assert artifact.exists()
    assert result["train_rows"] == 10
    assert result["test_rows"] == 2
    assert {"mae", "rmse", "r2"} <= result["metrics"].keys()
