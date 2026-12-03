import numpy as np
import pytest

from scripts.calibration.calibrate import fit_platt_scaling
from scripts.calibration.select_thresholds import select_optimal_threshold


def test_platt_calibration_uses_only_observed_binary_pairs():
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    targets = np.array([0, 0, 1, 1])

    calibrator = fit_platt_scaling(probabilities, targets, min_samples=4)

    assert calibrator.n_features_in_ == 1
    assert calibrator.classes_.tolist() == [0.0, 1.0]


def test_platt_calibration_blocks_single_class_without_fabricated_rows():
    with pytest.raises(ValueError, match="both binary classes"):
        fit_platt_scaling(np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0]), min_samples=2)


def test_threshold_selection_blocks_missing_validation_class():
    with pytest.raises(ValueError, match="both binary classes"):
        select_optimal_threshold(
            np.array([0.1, 0.2, 0.3]),
            np.array([0, 0, 0]),
            np.array([0.25, 0.5, 0.75]),
        )
