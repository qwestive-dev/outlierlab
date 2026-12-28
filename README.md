# outlierlab

Fit a reference batch. Score new observations. Inspect what changed.

Outlierlab combines an Isolation Forest with reference-derived thresholds and
per-feature population stability index (PSI) reports. It is a local ML experiment
for numeric CSV data, with repeatable seeds and explicit evaluation boundaries.

## Run

Python 3.11 or newer. From the repository folder:

```bash
python -m pip install -r requirements.txt
python -m outlierlab reference.csv current.csv --features x,y,z --label outlier --output demo-report.json
python -m unittest -v
```

Windows users can substitute `py`; macOS/Linux users can substitute `python3`.
An optional `python -m pip install -e .` installs the `outlierlab` command.

## Use your own data

Supply two CSVs with the same named numeric columns:

```bash
python -m outlierlab training.csv latest.csv --features requests,latency,errors --output report.json
```

The optional `--label` column belongs only in the current batch and must contain
both 0 and 1 values. It is used for evaluation, never for fitting the model.
The CLI rejects using the label column as a feature.

## Method

1. Validate dimensions and reject missing/nonfinite feature values.
2. Fit 128 isolation trees using **only the reference rows**.
3. Set an alert threshold at the reference score's 95th percentile by default.
4. Score the current batch, where higher means more unusual.
5. Compute PSI using bin edges derived from the reference distribution.
6. Show the largest deviations from reference feature medians for each row.

The `--tail` option changes the reference threshold quantile. It is not a promised
false-positive rate on future data. Feature deviations are descriptive diagnostics,
not Isolation Forest feature attributions or causal explanations.

## Reproducible demo

The CSVs contain synthetic values generated with NumPy seed 42: 300 reference
rows, 80 ordinary current rows and 20 deliberately distant outliers. The supplied
run flags 23 current rows and achieves ROC AUC/AP 1.0 on that easy synthetic fixture.
It is **not a real-world anomaly benchmark**. The raw scores are in `demo-report.json`.

## Limits

- Anomaly scores are not probabilities, fraud labels or trading recommendations.
- PSI has no universal significance cutoff; this tool reports the value directly.
- Reference data should reflect the expected operating regime. A contaminated
  or outdated reference can produce misleading alerts.
- Constant features receive special PSI bins so shifts do not disappear.
- Jobs are capped at 100,000 rows and 256 features. Models stay in memory; no
  unsafe pickle loading, remote model API or live monitoring is included.

## Tests

Ten tests cover outlier ranking, deterministic seeds, reference-only thresholds,
constant features, distribution shifts, malformed dimensions and invalid labels.
Local validation used Python 3.12 and scikit-learn 1.8.0. CI runs the same suite.

## Next

- Evaluate on a licensed real-world anomaly dataset.
- Add rolling-window evaluation without leaking future observations into training.
- Add report comparisons for changes to the reference set.

MIT license. Model implementation is provided by scikit-learn's
[IsolationForest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html).
