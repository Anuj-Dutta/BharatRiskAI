"""Train the production spatiotemporal multi-task model on known labels."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml
from ml.nowcasting.architecture import SpatiotemporalMTLNet
from reports.unified_feature_schema import (
    BASELINE_ORDER,
    CHANNEL_ORDER,
    INPUT_FRAME_COUNT,
    TARGET_HORIZON_OFFSETS,
    TEMPORAL_INTERVAL_MINUTES,
)

BASELINE_INDICES = tuple(CHANNEL_ORDER.index(name) for name in BASELINE_ORDER)
HAZARD_NAMES = ("thunderstorms", "cloudbursts", "flash_floods")


def blocked(reason: str, **details) -> None:
    """Emit an explicit blocked report and stop; never fabricate training results."""
    report = {"status": "blocked", "reason": reason, "generated_at": datetime.now(timezone.utc).isoformat(), **details}
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "training_blocked.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    raise RuntimeError(f"Training blocked: {reason} (see reports/training_blocked.json)")


def masked_mse_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked Brier loss for probabilistic binary forecasts over observed pixels."""
    if predictions.shape != targets.shape:
        raise ValueError(f"Prediction and target shapes differ: {predictions.shape} != {targets.shape}")
    if mask is None:
        mask = torch.isfinite(targets)
    mask = mask.bool() & torch.isfinite(targets)
    if mask.any() and ((targets[mask] < 0).any() or (targets[mask] > 1).any()):
        raise ValueError("Brier loss requires finite targets in the [0, 1] range")
    if mask.any() and not torch.isfinite(predictions[mask]).all():
        raise ValueError("Predictions for observed targets must be finite")
    if mask.any() and ((predictions[mask] < 0).any() or (predictions[mask] > 1).any()):
        raise ValueError("Brier loss requires probabilities in the [0, 1] range")
    valid_elements = mask.sum()
    if not valid_elements:
        return predictions.sum() * 0.0
    safe_predictions = torch.where(mask, predictions, torch.zeros_like(predictions))
    safe_targets = torch.where(mask, targets, torch.zeros_like(targets))
    return ((safe_predictions - safe_targets) ** 2).sum() / valid_elements


def compute_multitask_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: tuple[float, ...] = (1.0, 1.0, 1.0),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Average per-hazard Brier scores, excluding hazards without observed labels."""
    if predictions.ndim != 5 or predictions.shape[2] != len(HAZARD_NAMES):
        raise ValueError("Expected predictions shaped [batch, horizons, 3 hazards, height, width]")
    if len(weights) != len(HAZARD_NAMES) or any(not np.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Provide one finite, non-negative loss weight for each hazard")

    weighted_losses = []
    active_weights = []
    channel_losses = {}
    for idx, name in enumerate(HAZARD_NAMES):
        pred_c = predictions[:, :, idx, :, :]
        target_c = targets[:, :, idx, :, :]
        mask_c = torch.isfinite(target_c)
        if not mask_c.any():
            channel_losses[name] = 0.0
            continue
        loss_c = masked_mse_loss(pred_c, target_c, mask=mask_c)
        weight_c = float(weights[idx])
        weighted_losses.append(weight_c * loss_c)
        active_weights.append(weight_c)
        channel_losses[name] = float(loss_c.detach().cpu().item())

    if not active_weights or sum(active_weights) == 0:
        raise ValueError("Batch contains no observed targets with a positive loss weight")
    total_loss = torch.stack(weighted_losses).sum() / sum(active_weights)
    return total_loss, channel_losses


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (TypeError, AttributeError):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the multi-task spatiotemporal model.")
    parser.add_argument("--training-config", type=Path, default=ROOT / "configs" / "application" / "training.yaml")
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs" / "application" / "model.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--amp", action="store_true", default=None, help="Enable Automatic Mixed Precision (AMP).")
    parser.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false",
        default=None,
        help="Disable Automatic Mixed Precision (AMP).",
    )
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    training_config = yaml.safe_load(args.training_config.read_text(encoding="utf-8")) or {}
    model_config = yaml.safe_load(args.model_config.read_text(encoding="utf-8")) or {}
    args.epochs = args.epochs if args.epochs is not None else training_config["epochs"]
    args.seed = args.seed if args.seed is not None else training_config["seed"]
    args.patience = args.patience if args.patience is not None else training_config["patience"]
    args.amp = args.amp if args.amp is not None else training_config["mixed_precision"]
    args.lr = args.lr if args.lr is not None else training_config["learning_rate"]
    args.weight_decay = args.weight_decay if args.weight_decay is not None else training_config["weight_decay"]
    args.batch_size = args.batch_size if args.batch_size is not None else training_config["batch_size"]
    if model_config.get("loss", {}).get("type") != "masked_brier":
        raise ValueError("Model configuration must use masked_brier for probabilistic hazard outputs")
    loss_config = model_config["loss"]
    loss_weights = tuple(
        float(loss_config[name]["weight"])
        for name in ("thunderstorm", "cloudburst", "flash_flood")
    )
    input_channels = len(CHANNEL_ORDER)
    baseline_channels = len(BASELINE_ORDER)
    sequence_length = INPUT_FRAME_COUNT
    horizons = len(TARGET_HORIZON_OFFSETS)
    hidden_channels = int(model_config["hidden_channels"])
    num_heads = int(model_config["num_heads"])
    num_layers = int(model_config["num_layers"])
    dropout = float(model_config["dropout"])
    if int(model_config["input_channels"]) != input_channels:
        raise ValueError(f"Model config input_channels must be {input_channels}")
    if int(model_config["sequence_length"]) != sequence_length:
        raise ValueError(f"Model config sequence_length must be {sequence_length}")
    if len(model_config["forecast_horizons_hours"]) != horizons:
        raise ValueError(f"Model config must define {horizons} forecast horizons")
    if hidden_channels % num_heads:
        raise ValueError("hidden_channels must be divisible by num_heads")
    expected_horizons = [
        offset * TEMPORAL_INTERVAL_MINUTES / 60
        for offset in TARGET_HORIZON_OFFSETS
    ]
    if model_config["forecast_horizons_hours"] != expected_horizons:
        raise ValueError(f"Model forecast horizons must match the data contract: {expected_horizons}")

    index_path = ROOT / "data" / "datasets" / "final" / "index.csv"
    if not index_path.exists():
        blocked("data/datasets/final/index.csv does not exist; build known-label event-split sequences first.")
    
    set_determinism(args.seed)

    with index_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        blocked("final dataset index is empty.")

    period = training_config["historical_period"]
    start_date = date.fromisoformat(period["start_date"])
    configured_end_date = date.fromisoformat(period["end_date"])
    end_inclusive = bool(period.get("end_inclusive", True))
    end_date = configured_end_date
    if not end_inclusive:
        end_date -= timedelta(days=1)
    forecast_minutes = TARGET_HORIZON_OFFSETS[-1] * TEMPORAL_INTERVAL_MINUTES
    for row in rows:
        anchor = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        final_target = anchor + timedelta(minutes=forecast_minutes)
        if anchor.date() < start_date or final_target.date() > end_date:
            blocked(
                "dataset index contains samples outside the configured historical window.",
                sample_timestamp=row["timestamp"],
                start_date=start_date.isoformat(),
                end_date=end_date.isoformat(),
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not train_rows or not validation_rows or not test_rows:
        blocked(
            "date-based train, validation, and test splits must all contain samples.",
            train_samples=len(train_rows),
            validation_samples=len(validation_rows),
            test_samples=len(test_rows),
        )

    first = np.load(ROOT / train_rows[0]["input_path"], allow_pickle=False)
    channels = int(first["inputs"].shape[1])
    if first["inputs"].ndim != 4 or first["inputs"].shape[0] != sequence_length or channels != input_channels:
        blocked(
            "training sample dimensions do not match the canonical feature schema.",
            shape=first["inputs"].shape,
            expected_frames=sequence_length,
            expected_channels=input_channels,
        )
    if not np.isfinite(first["inputs"]).all():
        blocked("sequence inputs contain missing values; fit documented training-only imputation before training.")

    # Load normalization statistics strictly fitted on training split (Amphan)
    scaler_path = ROOT / "models" / "preprocessing" / "scaler.json"
    if not scaler_path.exists():
        blocked("training-only normalization statistics are missing; run the normalize stage first.")
    norm_info = json.loads(scaler_path.read_text(encoding="utf-8"))
    if len(norm_info.get("channels", [])) != input_channels + baseline_channels:
        blocked(
            "normalization statistics do not match the configured sequence and baseline channels.",
            channels=len(norm_info.get("channels", [])),
        )
    expected_scaler_names = list(CHANNEL_ORDER) + [f"baseline_{name}" for name in BASELINE_ORDER]
    actual_scaler_names = [channel.get("name") for channel in norm_info["channels"]]
    if actual_scaler_names != expected_scaler_names:
        blocked(
            "normalization channel order does not match the model feature schema.",
            expected=expected_scaler_names,
            actual=actual_scaler_names,
        )

    # Dynamic-channel and baseline statistics must use the same schema order as model tensors.
    seq_means = np.array([c["mean"] for c in norm_info["channels"][:input_channels]], dtype=np.float32).reshape(1, input_channels, 1, 1)
    seq_stds = np.array([max(c["std"], 1e-7) for c in norm_info["channels"][:input_channels]], dtype=np.float32).reshape(1, input_channels, 1, 1)
    base_means = np.array([c["mean"] for c in norm_info["channels"][input_channels:]], dtype=np.float32).reshape(baseline_channels, 1, 1)
    base_stds = np.array([max(c["std"], 1e-7) for c in norm_info["channels"][input_channels:]], dtype=np.float32).reshape(baseline_channels, 1, 1)

    # Initialize model and optimizer
    model = SpatiotemporalMTLNet(
        input_channels=input_channels,
        baseline_channels=baseline_channels,
        hidden_channels=hidden_channels,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # AMP Setup: instantiate scaler before training loop
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict] = []
    checkpoint_dir = ROOT / "models" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    def load_dataset(items):
        input_list, base_list, target_list = [], [], []
        for row in items:
            raw_in = np.load(ROOT / row["input_path"], allow_pickle=False)["inputs"]
            raw_tgt = np.load(ROOT / row["target_path"], allow_pickle=False)["targets"]
            norm_in = (raw_in - seq_means) / seq_stds
            raw_base = raw_in[-1, list(BASELINE_INDICES), :, :]
            norm_base = (raw_base - base_means) / base_stds
            input_list.append(norm_in)
            base_list.append(norm_base)
            target_list.append(raw_tgt)
        inputs_t = torch.from_numpy(np.stack(input_list)).float().to(device)
        baseline_t = torch.from_numpy(np.stack(base_list)).float().to(device)
        targets_t = torch.from_numpy(np.stack(target_list)).float().to(device)
        return inputs_t, baseline_t, targets_t

    print("Pre-loading training and validation splits into memory for accelerated training...")
    train_inputs, train_baseline, train_targets = load_dataset(train_rows)
    val_inputs, val_baseline, val_targets = load_dataset(validation_rows)

    print(f"Starting training: {len(train_rows)} train samples, {len(validation_rows)} validation samples.")
    print(f"Device: {device} | AMP: {args.amp} | Max Epochs: {args.epochs} | Early Stopping Patience: {args.patience}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_batch_losses = []
        train_task_losses_accum = {h: [] for h in HAZARD_NAMES}

        for start in range(0, len(train_rows), args.batch_size):
            inputs = train_inputs[start:start + args.batch_size]
            baseline = train_baseline[start:start + args.batch_size]
            targets = train_targets[start:start + args.batch_size]

            # 1. Zero gradients
            optimizer.zero_grad(set_to_none=True)

            # 2. Forward pass and loss inside autocast
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(inputs, baseline)
                total_loss, task_losses = compute_multitask_loss(outputs, targets, weights=loss_weights)

            # 3. Scale composite loss and backpropagate
            scaler.scale(total_loss).backward()

            # 4. Update weights
            scaler.step(optimizer)

            # 5. Update scaler factor
            scaler.update()

            train_batch_losses.append((total_loss.item(), inputs.shape[0]))
            for h, l in task_losses.items():
                train_task_losses_accum[h].append((l, inputs.shape[0]))

        train_loss = float(np.average(
            [loss for loss, _ in train_batch_losses],
            weights=[batch_size for _, batch_size in train_batch_losses],
        ))

        # Validation evaluation
        model.eval()
        val_batch_losses = []
        val_task_losses_accum = {h: [] for h in HAZARD_NAMES}
        val_brier_numerator = 0.0
        val_brier_denominator = 0

        with torch.inference_mode():
            for start in range(0, len(validation_rows), args.batch_size):
                inputs = val_inputs[start:start + args.batch_size]
                baseline = val_baseline[start:start + args.batch_size]
                targets = val_targets[start:start + args.batch_size]

                outputs = model(inputs, baseline)
                loss, task_losses = compute_multitask_loss(outputs, targets, weights=loss_weights)
                val_batch_losses.append((loss.item(), inputs.shape[0]))
                for h, l in task_losses.items():
                    val_task_losses_accum[h].append((l, inputs.shape[0]))

                finite_mask = torch.isfinite(targets)
                safe_outputs = torch.where(finite_mask, outputs, torch.zeros_like(outputs))
                safe_targets = torch.where(finite_mask, targets, torch.zeros_like(targets))
                val_brier_numerator += ((safe_outputs - safe_targets) ** 2).sum().item()
                val_brier_denominator += int(finite_mask.sum().item())

        val_loss = float(np.average(
            [loss for loss, _ in val_batch_losses],
            weights=[batch_size for _, batch_size in val_batch_losses],
        ))
        val_brier = val_brier_numerator / max(val_brier_denominator, 1)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "validation_loss": val_loss,
            "validation_brier": val_brier,
            "train_task_losses": {
                h: float(np.average(
                    [loss for loss, _ in task_losses],
                    weights=[batch_size for _, batch_size in task_losses],
                ))
                for h, task_losses in train_task_losses_accum.items()
            },
            "val_task_losses": {
                h: float(np.average(
                    [loss for loss, _ in task_losses],
                    weights=[batch_size for _, batch_size in task_losses],
                ))
                for h, task_losses in val_task_losses_accum.items()
            },
        }
        history.append(record)
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | Val Brier: {val_brier:.5f}")

        # Early stopping and checkpointing
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "input_channels": input_channels,
                    "baseline_channels": baseline_channels,
                    "sequence_length": sequence_length,
                    "hidden_channels": hidden_channels,
                    "num_heads": num_heads,
                    "num_layers": num_layers,
                    "dropout": dropout,
                    "horizons": horizons,
                    "validation_loss": best_val_loss,
                    "val_loss": best_val_loss,
                    "epoch": epoch,
                    "seed": args.seed,
                    "model_class": "SpatiotemporalMTLNet",
                    "normalization": norm_info,
                },
                checkpoint_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}: val_loss did not improve for {args.patience} consecutive epochs.")
                break

    time_elapsed = time.time() - start_time
    early_stopped = epochs_without_improvement >= args.patience

    # Finalize training metadata
    metadata = {
        "status": "completed",
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "best_validation_loss": best_val_loss,
        "time_elapsed_seconds": round(time_elapsed, 2),
        "early_stopped": early_stopped,
        "device": str(device),
        "amp_enabled": amp_enabled,
        "historical_period": {
            "start_date": start_date.isoformat(),
            "end_date": configured_end_date.isoformat(),
            "end_inclusive": end_inclusive,
            "timezone": period.get("timezone", "UTC"),
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "patience": args.patience,
            "seed": args.seed,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "amp": args.amp,
            "batch_size": args.batch_size,
            "loss": "masked_brier",
            "loss_weights": list(loss_weights),
            "input_channels": input_channels,
            "baseline_channels": baseline_channels,
            "sequence_length": sequence_length,
            "hidden_channels": hidden_channels,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "horizons": horizons,
        },
        "split_counts": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "test": len(test_rows),
            "development_fraction": (len(train_rows) + len(validation_rows)) / len(rows),
            "locked_test_fraction": len(test_rows) / len(rows),
        },
        "history": history,
    }
    (checkpoint_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Materialize split predictions from best checkpoint for downstream stages
    best = torch.load(checkpoint_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    model.eval()

    def write_predictions(items_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor], output_name: str) -> None:
        inputs_all, baseline_all, targets_all = items_tensors
        if inputs_all.shape[0] == 0:
            return
        prob_batches = []
        with torch.inference_mode():
            for start in range(0, inputs_all.shape[0], args.batch_size):
                inputs = inputs_all[start:start + args.batch_size]
                baseline = baseline_all[start:start + args.batch_size]
                outputs = model(inputs, baseline)
                prob_batches.append(outputs.cpu().numpy())
        probabilities = np.concatenate(prob_batches, axis=0)
        targets = targets_all.cpu().numpy()
        logits = np.log(np.clip(probabilities, 1e-6, 1 - 1e-6) / np.clip(1 - probabilities, 1e-6, 1))
        np.savez_compressed(
            ROOT / "data" / "datasets" / "final" / output_name,
            probabilities=probabilities,
            targets=targets,
            logits=logits,
        )

    test_inputs, test_baseline, test_targets = load_dataset(test_rows)
    write_predictions((val_inputs, val_baseline, val_targets), "validation_predictions.npz")
    write_predictions((test_inputs, test_baseline, test_targets), "test_predictions.npz")

    summary = {
        "status": "trained",
        "device": str(device),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "early_stopped": early_stopped,
        "time_elapsed_seconds": round(time_elapsed, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
