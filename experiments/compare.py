"""Summarise matched outputs and calculate the manuscript's guide-level paired intervals."""

import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


def read_condition(root, task, dataset, variant):
    if task == "overlap" or (task == "ablation" and dataset == "deepcrispr"):
        seeds = [12345, 23456, 34567]
    else:
        seeds = [123] if variant == "CRISPR-Net" else [12345]
    records = []
    reference = None
    for seed in seeds:
        folder = root / task / dataset / variant / str(seed)
        record = json.loads((folder / "metrics.json").read_text())
        if (record["task"], record["dataset"], record["variant"], record["seed"]) != (
            task,
            dataset,
            variant,
            seed,
        ):
            raise ValueError(f"Unexpected metadata in {folder}")
        expected_folds = 5 if task in ("support", "unseen", "coordinates") else 1
        if len(record["folds"]) != expected_folds:
            raise ValueError(f"Incomplete fold set in {folder}")
        # Test rows and labels must match even for the deletion control where
        # different variants intentionally have different training rows.
        fold_rows = []
        for i in range(expected_folds):
            with np.load(folder / f"fold_{i}.npz") as split:
                fold_rows.append(np.column_stack((split["test"], split["origin_test"], split["y"])))
        rows = np.concatenate(fold_rows)
        if reference is not None:
            np.testing.assert_array_equal(rows, reference)
        reference = rows
        records.append(record)
    return records, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=("ablation", "overlap", "unseen", "transfer", "support", "coordinates")
    )
    parser.add_argument("--dataset", required=True, choices=("deepcrispr", "site", "circle"))
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/experiments",
    )
    args = parser.parse_args()
    left, rows = read_condition(args.output_dir, args.task, args.dataset, args.left)
    right, other = read_condition(args.output_dir, args.task, args.dataset, args.right)
    np.testing.assert_array_equal(rows, other)
    seed = 20261019
    if args.task in ("unseen", "transfer"):
        seed = 12345
    elif args.task == "ablation" and args.dataset != "deepcrispr":
        seed = 20261115
    guides = sorted(left[0]["per_guide"])
    for record in left + right:
        if record["inputs_sha256"] != left[0]["inputs_sha256"]:
            raise ValueError("Data files differ between the runs being compared")
        if sorted(record["per_guide"]) != guides:
            raise ValueError("Compared conditions have different guide support")
    draws = np.random.default_rng(seed).integers(0, len(guides), size=(10000, len(guides)))
    report = {"left": args.left, "right": args.right, "bootstrap_seed": seed, "guides": len(guides)}
    for label, records in (("left_summary", left), ("right_summary", right)):
        report[label] = {}
        for name in ("auprc", "ap", "macro_ap", "macro_recall_at_20", "macro_recall_at_50"):
            values = [record["metrics"][name] for record in records]
            report[label][name] = {"mean": float(np.mean(values)), "training_seeds": len(records)}
            if len(values) > 1:
                report[label][name]["sample_sd"] = float(np.std(values, ddof=1))
    for metric in ("ap", "recall_at_20", "recall_at_50"):
        guide_means = []
        for records in (left, right):
            values = [[record["per_guide"][g][metric] for g in guides] for record in records]
            guide_means.append(np.mean(values, axis=0))
        delta = guide_means[0] - guide_means[1]
        report["delta_macro_" + metric] = {
            "mean": float(delta.mean()),
            "ci95": np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
