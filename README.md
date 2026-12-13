# Freight rate estimation

Estimate the posted US dollar rate for a freight load using its origin, destination, date, equipment, distance and weight. This repository contains the estimator and reproduction instructions. Use the CSV files and scorer from the assessment distribution.

## Reproduce

Use Python 3.12 and leave the supplied inputs in their original directory. Both underscore and hyphen filenames in the employer materials are accepted.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export SPOTTER_DATA_DIR=/absolute/path/to/assessment/csv-files
export SPOTTER_SCORER=/absolute/path/to/assessment/score.py
python train.py --data-dir "$SPOTTER_DATA_DIR" --output-dir outputs
python "$SPOTTER_SCORER" \
  --predictions outputs/validation_predictions.csv \
  --december-predictions outputs/december_predictions.csv \
  --output-dir outputs/scorer_results
```

- `outputs/validation_predictions.csv` has the original template order and all 12,000 load IDs.
- `outputs/december_predictions.csv` preserves the 31 fixed-input chart rows and fills their rates.
- `outputs/scorer_results/candidate_december.png` comes from the unmodified supplied scorer.
- `outputs/metrics.json` records model comparison, the local holdout, and submission data checks. The scorer verifies structure and does not have the external labels.

## Validation and features

The labeled data covers January through October 2025. The two model-selection folds train through July and August and forecast August and September respectively. The winning model is evaluated on October after training through September. Final predictions come from a new fit on all labeled rows. The candidate objective is mean absolute dollar error. The training target is log dollars per mile, and the prediction is converted back to dollars on each load's own mileage.

The reference model uses median dollars per mile by equipment and distance band. Candidates compare an additive ridge model with splines and robust boosted trees. Non-positive weights become missing. Geographic coordinates are used directly where supplied and resolved from the training city lookup for the fixed December lane. The chart uses a candidate that needs no market index. The regression candidates never use load ID, and `quote_signal` is excluded because its relationship with the target changes direction across months.

The 12,000 November–December rows are never used to fit or select a model. They contain cities absent from the labeled data. Geographic features provide a fallback there. Local validation quantifies forward-in-time error, while accuracy on those new cities remains unmeasured without external labels.

## Results

The selected additive model uses core route and load attributes plus day of week. It uses neither the market index nor an annual term. Across the two selection months it achieved $93.61 mean absolute error, compared with $130.84 for the median baseline.

| October test, 4,853 loads | Median baseline | Additive model |
|---|---:|---:|
| MAE | $140.29 | $98.52 |
| WAPE | 5.90% | 4.14% |
| Median absolute percentage error | 3.23% | 1.45% |
| RMSE | $654.02 | $646.41 |

The model improves absolute error by 29.8% on October. Large label deviations contribute heavily to squared error, and the mean signed error is −$49.47. The supplied December lane is a controlled weekday profile. Its output is $817.44–$835.47, and the model does not estimate a December holiday effect from a single partial annual cycle.

The employer scorer validated all 12,000 final predictions and all 31 fixed December rows.

## Development and review

Coding agents assisted with implementation and an independent review of the time split, feature leakage risks, and output conformance. A separate model refit reproduced all rounded predictions, and the official scorer regenerated the December chart byte for byte.
