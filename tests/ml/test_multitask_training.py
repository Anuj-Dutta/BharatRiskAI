import pytest
import torch

from scripts.training.train_multitask import compute_multitask_loss, masked_mse_loss


def test_masked_brier_loss_ignores_unknown_pixels_and_empty_hazards():
    predictions = torch.tensor([[[[[0.2, 0.8]], [[1.0, 1.0]], [[0.5, 0.5]]]]])
    targets = torch.tensor([[[[[0.0, 1.0]], [[float("nan"), float("nan")]], [[1.0, 0.0]]]]])

    loss, per_hazard = compute_multitask_loss(predictions, targets)

    assert torch.isclose(loss, torch.tensor((0.04 + 0.25) / 2))
    assert per_hazard["thunderstorms"] == pytest.approx(0.04)
    assert per_hazard["cloudbursts"] == 0
    assert per_hazard["flash_floods"] == pytest.approx(0.25)


def test_masked_brier_loss_rejects_non_binary_probability_targets():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        masked_mse_loss(torch.tensor([0.5]), torch.tensor([2.0]))


def test_multitask_loss_rejects_batches_without_known_targets():
    predictions = torch.full((1, 1, 3, 1, 1), 0.5)
    targets = torch.full_like(predictions, float("nan"))

    with pytest.raises(ValueError, match="no observed targets"):
        compute_multitask_loss(predictions, targets)
