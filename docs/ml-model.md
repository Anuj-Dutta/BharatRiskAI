# Model training and evaluation

BharatRiskAI has two training paths with different purposes:

- `scripts/training/train_multitask.py` trains the production spatiotemporal
  model for thunderstorm, cloudburst, and flash-flood probability maps.
- `ml/training/train.py` trains a tabular Random Forest baseline from an
  explicitly supplied CSV or Parquet dataset.

Neither command creates synthetic training rows. Both require supplied data,
and the multitask trainer stops if its sequence index, known labels, or
training-only normalization statistics are missing.

## Data partitioning

The sequence builder assigns whole dates chronologically. Approximately 80% of
the samples form a development partition and approximately 20% form the locked
test partition. The development partition is subdivided into model-fitting and
validation dates; validation is used for early stopping and calibration, while
the test set remains untouched until final evaluation. Whole-date grouping
prevents adjacent frames from the same date from crossing partition boundaries.
With few dates or uneven group sizes, the exact sample percentages can vary.

The Random Forest baseline makes a chronological split using 80% for fitting
and 20% for testing. It rounds the training boundary upward so the test portion
does not accidentally grow because of integer truncation. Median imputation is
part of its sklearn pipeline and is fitted only on its training rows.
The older demo CSVs under `ml/datasets/processed/` are retained unchanged as
historical data; they are not used automatically by this trainer.

## Probabilistic objective

The multitask network applies a sigmoid to each hazard output, so its outputs
are probabilities. The objective is masked Brier loss:

```text
Brier loss = mean((forecast_probability - observed_binary_label) ** 2)
```

For binary outcomes this is a proper scoring rule: in expectation, reporting
the true event probability minimizes the score. It also matches the validation
Brier metric and the downstream probability calibration workflow. Positive
class weighting or focal loss would change the probability target and make
calibration less direct, so neither is used as the default objective.

Unknown labels are represented by non-finite target pixels and are excluded
from the loss. A hazard with no observed pixels in a batch is omitted from that
batch's weighted objective instead of being treated as a zero-loss task. The
three configured hazard weights are in
[`configs/application/model.yaml`](../configs/application/model.yaml).

## Configuration and outputs

The historical window, random seed, epoch limit, patience, optimizer settings,
and batch size are configured in
[`configs/application/training.yaml`](../configs/application/training.yaml).
Architecture dimensions, dropout, forecast horizons, and loss weights are in
[`configs/application/model.yaml`](../configs/application/model.yaml).

Run the training stage explicitly:

```powershell
python scripts/run_pipeline.py --stage train
```

Training writes the selected checkpoint and metadata to
`models/checkpoints/`, plus validation and test predictions below
`data/datasets/final/`. Existing model files are not changed unless this
training command is run. Calibration, threshold selection, and evaluation are
separate stages and must use the generated outputs for the same dataset
version.

## Interpreting results

Proxy-label metrics measure agreement with the proxy definition, not confirmed
hazard forecasting skill. Report the label source, time period, independent
event/date count, split sizes, and target coverage alongside model scores.
Do not treat a successful training run as evidence of operational readiness
without independent observed events and a locked test evaluation.
