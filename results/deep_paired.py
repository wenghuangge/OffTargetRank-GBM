"""Recompute the paired guide-cluster bootstrap for the DeepCRISPR main comparison."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DRAWS = 1000
SEED = 12345


def load_scores(path, fields, expected_rows, labels):
    """Return predictions ordered by the frozen test split; refuse full-cohort NPZs."""
    with np.load(path, allow_pickle=False) as bundle:
        rows, y, scores = (bundle[key] for key in fields)
    if rows.ndim != 1 or rows.shape != scores.shape or rows.shape != y.shape:
        raise ValueError(f"Prediction arrays have incompatible shapes in {path}")
    if not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(f"Test indices must be integers in {path}")
    order = np.argsort(rows)
    if not np.array_equal(rows[order], np.sort(expected_rows)):
        raise ValueError(f"Row indices do not match the complete frozen test split: {path}")
    if not np.array_equal(y, labels[rows]):
        raise ValueError(f"Labels do not match the data file: {path}")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError(f"Invalid prediction scores in {path}")
    positions = np.searchsorted(rows[order], expected_rows)
    return scores[order[positions]]


def metrics(labels, scores, weights, guide_counts, per_guide_ap, positive_guides):
    precision, recall, _ = precision_recall_curve(labels, scores, sample_weight=weights)
    return {
        "pr_auc_trapezoid": float(auc(recall, precision)),
        "ap": float(-np.sum(np.diff(recall) * precision[:-1])),
        "macro_ap_positive_guides": float(np.average(per_guide_ap, weights=guide_counts[positive_guides])),
    }


def compare(frame, lightgbm, mbtf):
    labels = frame["label"].to_numpy()
    _, rows = train_test_split(np.arange(len(labels)), stratify=labels, test_size=.2, random_state=SEED)
    predictions = {
        "LightGBM": load_scores(lightgbm, ("indices", "labels", "probabilities"), rows, labels),
        "MBTF": load_scores(mbtf, ("rows", "y", "p"), rows, labels),
    }
    labels = labels[rows]
    guides, group = np.unique(frame["target_dna"].iloc[rows].str[:20], return_inverse=True)
    positive = np.bincount(group, weights=labels) > 0
    # Keep positive-free guides in pooled metrics and in the sampling population.
    # Only the equal-guide macro AP excludes them from its average.
    groups = [np.flatnonzero(group == idx) for idx in np.flatnonzero(positive)]
    aps = {name: np.array([average_precision_score(labels[ix], scores[ix]) for ix in groups])
           for name, scores in predictions.items()}

    def evaluate(counts):
        return {name: metrics(labels, scores, counts[group], counts, aps[name], positive)
                for name, scores in predictions.items()}

    point = evaluate(np.ones(len(guides), dtype=int))
    keys = list(point["LightGBM"])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(DRAWS):
        counts = np.bincount(rng.integers(len(guides), size=len(guides)), minlength=len(guides))
        weights = counts[group]
        if not weights[labels == 1].any() or not weights[labels == 0].any():
            continue
        values = evaluate(counts)
        draws.append([values["LightGBM"][key] - values["MBTF"][key] for key in keys])
    if not draws:
        raise ValueError("No draw contained both classes")
    draws = np.array(draws)
    intervals = {
        key: {
            "observed_delta": point["LightGBM"][key] - point["MBTF"][key],
            "percentile95": np.quantile(draws[:, col], [.025, .975]).tolist(),
            "fraction_draws_nonpositive": float((draws[:, col] <= 0).mean()),
        }
        for col, key in enumerate(keys)
    }
    differences = aps["LightGBM"] - aps["MBTF"]
    return {
        "test_rows": len(rows), "positive_test_rows": int(labels.sum()),
        "guides": len(guides), "positive_guides": int(positive.sum()),
        "point": point,
        "guide_ap_comparison": {
            "higher": int((differences > 0).sum()), "tied": int((differences == 0).sum()),
            "lower": int((differences < 0).sum()),
        },
        "guide_cluster_bootstrap": {
            "rounds": DRAWS, "seed": SEED, "valid": len(draws), "skipped": DRAWS - len(draws),
            "intervals": intervals,
        },
    }


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--data", type=Path, default=ROOT / "data/raw/deepcrispr.csv")
    command.add_argument("--lightgbm", type=Path, default=ROOT / "outputs/model/deepcrispr_test_scores.npz")
    command.add_argument("--mbtf", type=Path, default=ROOT / "outputs/baselines/CRISPR-MBTF/deep/test_predictions.npz")
    command.add_argument("--out", type=Path, default=ROOT / "outputs/paper/deep_paired.json")
    args = command.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    expected = next(row["sha256"] for row in manifest if row["path"] == "raw/deepcrispr.csv")
    if not args.data.is_file():
        command.error("Missing DeepCRISPR CSV; prepare the main benchmark data first.")
    if hashlib.sha256(args.data.read_bytes()).hexdigest() != expected:
        command.error("DeepCRISPR data differ from the frozen benchmark release.")
    if not args.lightgbm.is_file() or not args.mbtf.is_file():
        command.error("Generate both test prediction NPZs first; see results/README.md.")
    frame = pd.read_csv(args.data, usecols=["target_dna", "label"])
    result = compare(frame, args.lightgbm, args.mbtf)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
