"""Recompute paired, guide-clustered pooled AUPRC differences on SITE-seq and CIRCLE-seq."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve
from sklearn.model_selection import train_test_split

from deep_paired import ROOT, SEED, load_scores

CONTRASTS = {"site": ("on_seq", "R-CRISPR"), "circle": ("sgRNA_seq", "CRISPR-IP")}
DRAWS = 10_000


def pooled_auprc(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    return float(auc(recall, precision))


def bootstrap_areas(labels, scores, groups, weights):
    """Integrate each clustered PR curve at all thresholds where recall changes."""
    thresholds = np.unique(scores[labels == 1])
    totals, positives = [], []
    for group in range(weights.shape[1]):
        selected = groups == group
        for table, subset in ((totals, selected), (positives, selected & (labels == 1))):
            ordered = np.sort(scores[subset])
            # Count predictions strictly above, then at or above, each threshold.
            table.append(
                [
                    len(ordered) - ordered.searchsorted(thresholds, side=side)
                    for side in ("right", "left")
                ]
            )
    totals, positives = np.asarray(totals), np.asarray(positives)
    areas = []
    for chunk in np.array_split(weights, 40):
        n_before, n_after = (chunk @ totals[:, i] for i in range(2))
        p_before, p_after = (chunk @ positives[:, i] for i in range(2))
        precision_before = np.divide(
            p_before, n_before, out=np.ones_like(n_before), where=n_before > 0
        )
        precision_after = np.divide(p_after, n_after, out=np.zeros_like(n_after), where=n_after > 0)
        hits = p_after - p_before
        areas.extend(
            ((precision_before + precision_after) * hits).sum(axis=1) / (2 * hits.sum(axis=1))
        )
    areas = np.asarray(areas)
    # Cross-check a fixed selection against literal row replication and sklearn integration.
    for draw in (0, 1, 2, 3, 4, *range(1000, DRAWS, 1000)):
        rows = np.repeat(np.arange(len(labels)), weights[draw, groups].astype(int))
        np.testing.assert_allclose(
            areas[draw], pooled_auprc(labels[rows], scores[rows]), atol=2e-14, rtol=0
        )
    return areas


def compare(dataset, data_dir, model_dir, baseline_dir):
    column, baseline = CONTRASTS[dataset]
    filename = f"{dataset}_seq.csv"
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    expected = next(row["sha256"] for row in manifest if row["path"] == f"raw/{filename}")
    source = data_dir / filename
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input differs from the frozen dataset: {source}")
    frame = pd.read_csv(source, usecols=[column, "label"])
    labels = frame.label.to_numpy()
    _, rows = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=SEED
    )
    y = labels[rows]
    row_hash = hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()
    label_hash = hashlib.sha256(y.astype("i1").tobytes()).hexdigest()
    frozen = json.loads((ROOT / "baselines/split_hashes.json").read_text())[dataset]
    if frozen != [row_hash, label_hash]:
        raise ValueError(f"Test records or labels differ from the published {dataset} split")
    predictions = (
        load_scores(
            model_dir / f"{dataset}_test_scores.npz",
            ("indices", "labels", "probabilities"),
            rows,
            labels,
        ),
        load_scores(
            baseline_dir / baseline / dataset / "test_predictions.npz",
            ("rows", "y", "p"),
            rows,
            labels,
        ),
    )
    canonical = frame[column].iloc[rows].str.upper().str.replace(r"[_-]", "", regex=True).str[:-3]
    if not canonical.str.fullmatch("[ACGT]{20}").all():
        raise ValueError("Unexpected guide format in the frozen data")
    guides, groups = np.unique(canonical.to_numpy(), return_inverse=True)
    n = len(guides)
    positive_guides = int(np.count_nonzero(np.bincount(groups, weights=y, minlength=n)))
    if positive_guides != n:
        raise ValueError("The published SITE and CIRCLE test sets have positives for every guide")
    selected = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    weights = np.zeros((DRAWS, n))
    np.add.at(weights, (np.arange(DRAWS)[:, None], selected), 1)
    lightgbm, reference = [pooled_auprc(y, pred) for pred in predictions]
    left, right = [bootstrap_areas(y, pred, groups, weights) for pred in predictions]
    lower, upper = np.quantile(left - right, (0.025, 0.975))
    return {
        "dataset": dataset,
        "baseline": baseline,
        "records": len(y),
        "pos": int(y.sum()),
        "biological_guides": n,
        "positive_guides": positive_guides,
        "main_auc": lightgbm,
        "baseline_auc": reference,
        "difference": lightgbm - reference,
        "lower": float(lower),
        "upper": float(upper),
        "draws": DRAWS,
        "seed": SEED,
        "row_sha256": row_hash,
        "label_sha256": label_hash,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "outputs/model")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "outputs/baselines")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/paper/random_split_paired.json")
    args = parser.parse_args()
    try:
        results = [
            compare(ds, args.data_dir, args.model_dir, args.baseline_dir) for ds in CONTRASTS
        ]
    except FileNotFoundError as error:
        parser.error(
            f"Missing input: {error.filename}. See results/README.md for preparation commands."
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(args.out.resolve())
