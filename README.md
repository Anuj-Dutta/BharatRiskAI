# BharatRiskAI

BharatRiskAI is a research pipeline for short-range, probabilistic severe-weather
forecasting over eastern India. Its working scope is data acquisition,
quality-control, feature processing, label construction, model training,
calibration, and evaluation.

The multi-task model forecasts thunderstorm, cloudburst, and flash-flood hazard
probabilities at five horizons: +2, +3, +4, +5, and +6 hours. Satellite-derived
proxy labels are kept distinct from confirmed observations; missing observations
remain unknown and are never treated as negative events.

## Data flow

```text
INSAT + QPE + IMDAA + terrain + verified hazard observations
                              |
                    audit and quality control
                              |
                feature extraction and alignment
                              |
                known-label sequence construction
                              |
                training-only normalization
                              |
              spatiotemporal multi-task training
                              |
                calibration and test evaluation
```

## Historical training window

The training window is configured in
[`configs/application/training.yaml`](configs/application/training.yaml):
2020-04-01 through 2020-09-27 inclusive, UTC. Sequence construction uses this
window and excludes forecast samples whose target horizon would extend beyond
it. Update the configuration deliberately if a different study period is
approved.

## Running the pipeline

Run commands from the repository root in PowerShell. The batch ML pipeline is
explicitly invoked; no scheduled training starts with the application. The
optional worker is separate from the default Docker Compose services.

```powershell
python scripts/run_pipeline.py --stage audit
python scripts/run_pipeline.py --stage extract
python scripts/run_pipeline.py --stage features
python scripts/run_pipeline.py --stage align
python scripts/run_pipeline.py --stage labels
python scripts/run_pipeline.py --stage sequence
python scripts/run_pipeline.py --stage validate
python scripts/run_pipeline.py --stage normalize
python scripts/run_pipeline.py --stage train
python scripts/run_pipeline.py --stage calibrate
python scripts/run_pipeline.py --stage thresholds
python scripts/run_pipeline.py --stage evaluate
```

`python scripts/run_pipeline.py --stage all` runs the listed stages in order,
including training. Do not run that command unless intentionally regenerating
derived outputs and model artifacts. The ingestion registry inspects files
already present below `data/`; external acquisition requires configured source
access and is not triggered by simply importing or starting the project. The
legacy MOSDAC polling loop has no product parser and now stops rather than
submitting fabricated feature values to inference.

The pipeline should stop when required inputs, labels, or schema contracts are
missing. It must not manufacture observations, fill unknown labels with
negative examples, or fall back to synthetic training data.

## Splits and objective

The sequence pipeline groups samples by date and keeps date groups in
chronological order. It reserves approximately 20% of dates/samples as a
locked test set. The other approximately 80% is the development set, with a
validation subset held inside it for early stopping and calibration. This keeps
the test set out of fitting, normalization, early stopping, and threshold
selection. Because dates are indivisible groups, the realized percentages may
vary slightly for unevenly sized dates or small datasets.

The neural model outputs probabilities in `[0, 1]`; its configured objective is
masked Brier loss (squared probability error). This is a proper scoring rule
for probabilistic forecasts. Pixels with unknown targets are excluded, and a
hazard with no known targets in a batch does not lower the loss. The separate
Random Forest trainer uses a chronological 80/20 split and fits imputation
inside its training-only estimator pipeline.

Training parameters and architecture settings live in
[`configs/application/training.yaml`](configs/application/training.yaml) and
[`configs/application/model.yaml`](configs/application/model.yaml). The split
and objective are explained further in [`docs/ml-model.md`](docs/ml-model.md)
and [`docs/data-pipeline-guide.md`](docs/data-pipeline-guide.md).

## Existing artifacts and input data

Existing checkpoints, metrics, and data are reference results and are not
modified by source edits or tests. Training stages write new outputs only when
explicitly run. Keep source observations immutable and retain their provenance
manifests when adding the configured historical data.

The current data inventory and known blockers are documented in
[`docs/data-pipeline-guide.md`](docs/data-pipeline-guide.md). The pipeline
requires contemporaneous satellite, atmospheric, rainfall, terrain, and
authoritative hazard-observation data before it can produce defensible
multi-hazard results.

## Focused validation

```powershell
python -m pytest tests/ml/test_flood_training.py tests/ml/test_data_pipeline_contracts.py tests/ml/test_sequence_assembly.py tests/ml/test_multitask_training.py -q
python -m compileall -q ml deep_learning scripts
```
