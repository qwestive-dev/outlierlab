"""Fit on a reference batch; score a separate current batch.

Feature deviations describe distance from reference medians. They are not
Isolation Forest feature attributions or causal explanations.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


def matrix(values, *, name, minimum_rows=1):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or len(array) < minimum_rows or array.shape[1] < 1:
        raise ValueError(f"{name} must be a matrix with at least {minimum_rows} rows")
    if array.shape[0] > 100000 or array.shape[1] > 256:
        raise ValueError("limit is 100000 rows and 256 features")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def population_stability_index(reference, current, *, bins=10):
    reference, current = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    if reference.ndim != 1 or current.ndim != 1 or not len(reference) or not len(current):
        raise ValueError("PSI inputs must be nonempty one-dimensional arrays")
    if not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("PSI inputs must be finite")
    if not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    if reference.min() == reference.max():
        center = float(reference[0])
        radius = max(abs(center) * 1e-9, 1e-9)
        edges = np.array([-np.inf, center - radius, center + radius, np.inf])
    else:
        cuts = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.concatenate(([-np.inf], cuts, [np.inf]))
    expected = np.histogram(reference, bins=edges)[0].astype(float) + 0.5
    observed = np.histogram(current, bins=edges)[0].astype(float) + 0.5
    expected /= expected.sum()
    observed /= observed.sum()
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def compare(reference, current, *, feature_names=None, reference_tail=0.05,
            seed=42, labels=None):
    reference = matrix(reference, name="reference", minimum_rows=8)
    current = matrix(current, name="current")
    if reference.shape[1] != current.shape[1]:
        raise ValueError("reference and current must have the same feature count")
    if not 0 < reference_tail < 0.5:
        raise ValueError("reference_tail must be in (0, 0.5)")
    names = feature_names or [f"feature_{i}" for i in range(reference.shape[1])]
    if (len(names) != reference.shape[1] or len(set(names)) != len(names)
            or not all(isinstance(name, str) and name.strip() for name in names)):
        raise ValueError("feature names must be nonempty, unique, and match feature count")
    model = IsolationForest(n_estimators=128, max_samples=min(256, len(reference)),
                            contamination="auto", random_state=seed, n_jobs=1)
    model.fit(reference)
    # Higher = more unusual. This is a score, not a probability.
    reference_scores = -model.score_samples(reference)
    scores = -model.score_samples(current)
    threshold = float(np.quantile(reference_scores, 1 - reference_tail))
    median = np.median(reference, axis=0)
    scale = 1.4826 * np.median(np.abs(reference - median), axis=0)
    scale = np.where(scale > 1e-12, scale, np.maximum(np.std(reference, axis=0), 1e-12))
    rows = []
    for index, row in enumerate(current):
        deviation = np.abs((row - median) / scale)
        strongest = sorted(range(len(names)), key=lambda i: (-deviation[i], names[i]))[:3]
        rows.append({"row": index, "score": round(float(scores[index]), 8),
                     "flagged": bool(scores[index] > threshold),
                     "largest_reference_deviations": [
                         {"feature": names[i], "robust_deviation": round(float(deviation[i]), 4)}
                         for i in strongest]})
    drift = [{"feature": name, "psi": round(population_stability_index(
        reference[:, index], current[:, index]), 6),
        "reference_median": float(median[index]),
        "current_median": float(np.median(current[:, index]))}
        for index, name in enumerate(names)]
    result = {"method": "Isolation Forest + reference-quantile threshold",
              "reference_rows": len(reference), "current_rows": len(current),
              "seed": seed, "threshold": threshold, "reference_tail": reference_tail,
              "flagged": sum(row["flagged"] for row in rows),
              "rows": sorted(rows, key=lambda row: (-row["score"], row["row"])),
              "drift": sorted(drift, key=lambda row: (-row["psi"], row["feature"])),
              "limitations": ["Anomaly scores are not probabilities or fraud labels.",
                              "PSI is descriptive; it has no universal significance cutoff.",
                              "Feature deviations are not model attributions."]}
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != (len(current),) or not np.isin(labels, [0, 1]).all():
            raise ValueError("labels must contain one 0 or 1 per current row")
        if len(np.unique(labels)) != 2:
            raise ValueError("evaluation needs both positive and negative labels")
        result["evaluation"] = {"roc_auc": float(roc_auc_score(labels, scores)),
                                "average_precision": float(average_precision_score(labels, scores))}
    return result


import argparse
import csv
import json
from pathlib import Path
import sys



def load(path, names, label=None):
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("CSV exceeds 32 MiB")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = names + ([label] if label else [])
        if not reader.fieldnames or any(name not in reader.fieldnames for name in required):
            raise ValueError(f"missing CSV columns: {required}")
        rows, labels = [], []
        for number, row in enumerate(reader, 2):
            try:
                rows.append([float(row[name]) for name in names])
                if label:
                    labels.append(int(row[label]))
            except (ValueError, TypeError) as error:
                raise ValueError(f"invalid numeric value on CSV line {number}") from error
            if len(rows) > 100000:
                raise ValueError("CSV exceeds 100000 rows")
    return rows, labels if label else None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare reference and current numeric CSV batches")
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--features", required=True, help="comma-separated numeric feature columns")
    parser.add_argument("--label", help="optional current-batch 0/1 evaluation label, excluded from features")
    parser.add_argument("--tail", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    names = [name.strip() for name in args.features.split(",")]
    try:
        if args.label in names:
            raise ValueError("evaluation labels cannot be used as input features")
        reference, _ = load(args.reference, names)
        current, labels = load(args.current, names, args.label)
        result = compare(reference, current, feature_names=names,
                         reference_tail=args.tail, labels=labels)
        output = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
        return 0
    except (OSError, ValueError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
