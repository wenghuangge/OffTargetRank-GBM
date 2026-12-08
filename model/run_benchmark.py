#!/usr/bin/env python3
"""Reproduce the LightGBM results on the three fixed, stratified random splits.

The final configurations are:

* DeepCRISPR: 312 features, positive-class weight 5, 653 trees.
* SITE-seq: 222 features, positive-class weight 20, 701 trees.
* CIRCLE-seq: 229 features, positive-class weight 20, 1,200 trees.

Each run fits the model on 80% of the records and evaluates accuracy,
precision, recall, F1, AUROC and AUPRC on the remaining 20%. LightGBM and
the numerical libraries use one CPU thread. Random seeds are fixed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Set the thread limits before importing numerical libraries so that BLAS and
# OpenMP also use a single CPU thread.
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


# Seed for the outer split and LightGBM. The inner split uses SEED + 1.
SEED = 12345

# DeepCRISPR aligns a 20 nt protospacer and a 3 nt PAM.
DEEP_LENGTH = 23

# DeepCRISPR uses four bases and a gap. Unrecognized characters map to the gap.
DEEP_BASES = "ATCG-"

# SITE-seq and CIRCLE-seq additionally retain N for an undetermined base.
EXTERNAL_ALPHABET = "ATCG-N"


# Final configurations selected within each dataset's training partition.
CONFIGS = {
    "deepcrispr": {
        "data_file": "deepcrispr.csv",
        "features": 312,
        "num_boost_round": 653,
        "scale_pos_weight": 5.0,
        "paper": {
            "accuracy": 0.997324,
            "precision": 0.658065,
            "recall": 0.778626,
            "f1": 0.713287,
            "auroc": 0.996556,
            "auprc": 0.782451,
        },
    },
    "site": {
        "data_file": "site_seq.csv",
        "features": 222,
        "num_boost_round": 701,
        "scale_pos_weight": 20.0,
        "paper": {
            "accuracy": 0.986,
            "precision": 0.556,
            "recall": 0.875,
            "f1": 0.680,
            "auroc": 0.991,
            "auprc": 0.850,
        },
    },
    "circle": {
        "data_file": "circle_seq.csv",
        "features": 229,
        "num_boost_round": 1200,
        "scale_pos_weight": 20.0,
        "paper": {
            "accuracy": 0.978,
            "precision": 0.351,
            "recall": 0.870,
            "f1": 0.501,
            "auroc": 0.985,
            "auprc": 0.716,
        },
    },
}


def encode_fixed(series: pd.Series, length: int, alphabet: str) -> np.ndarray:
    """Encode one sequence per row and one alignment position per column.

    Normalize underscores to hyphens, right-pad shorter sequences with gaps
    and truncate longer sequences to the requested length.
    """
    values = series.astype(str).str.upper().str.replace("_", "-", regex=False)
    values = values.str.pad(length, side="right", fillchar="-").str[:length]
    raw = np.frombuffer(
        "".join(values).encode("ascii", errors="replace"), dtype=np.uint8
    ).reshape(-1, length)
    default = alphabet.index("N") if "N" in alphabet else alphabet.index("-")
    lookup = np.full(256, default, dtype=np.uint8)
    for index, char in enumerate(alphabet):
        lookup[ord(char)] = index
    return lookup[raw]


def make_crisot_lookup(
    table: pd.DataFrame, alphabet: str, pair_count: int
) -> np.ndarray:
    """Index the CRISOT scores by ordered base pair and protospacer position.

    The table covers the first 20 positions. Pairs absent from the table
    receive a score of zero. The feature builders leave PAM scores at zero.
    """
    lookup = np.zeros((pair_count, 20), dtype=np.float32)
    width = len(alphabet)
    for guide_index, guide_base in enumerate(alphabet):
        for off_index, off_base in enumerate(alphabet):
            key = guide_base + off_base
            if key in table.index:
                lookup[guide_index * width + off_index] = table.loc[
                    key, [f"Pos_{position}" for position in range(1, 21)]
                ].to_numpy(np.float32)
    return lookup


def build_deepcrispr_features(
    frame: pd.DataFrame, table: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Return features, binary labels, column names and categorical column indices.

    The 312 DeepCRISPR columns comprise 92 positional sequence features,
    184 epigenetic signals, 23 CRISOT scores, 12 sums and one guide identifier.
    """
    # Encode the two sequences separately, keeping the order in each pair code.
    guide = encode_fixed(frame["target_dna"], DEEP_LENGTH, DEEP_BASES)
    off = encode_fixed(frame["off_seq"], DEEP_LENGTH, DEEP_BASES)
    pair = (guide.astype(np.int16) * len(DEEP_BASES) + off).astype(np.int16)

    # Read the four epigenetic tracks at each of the target and candidate sites.
    epi_channels = []
    for prefix in ("target_epi", "off_epi"):
        for index in range(1, 5):
            # The source CSV uses A for signal present and N for signal absent.
            encoded = encode_fixed(frame[f"{prefix}_{index}"], DEEP_LENGTH, DEEP_BASES)
            epi_channels.append((encoded == 0).astype(np.float32))
    epi = np.stack(epi_channels, axis=-1)

    # Record each difference and look up the CRISOT score for that pair and position.
    mismatch = (guide != off).astype(np.float32)
    score_lookup = make_crisot_lookup(table, DEEP_BASES, len(DEEP_BASES) ** 2)
    crisot = np.zeros((len(frame), DEEP_LENGTH), dtype=np.float32)
    for position in range(20):
        crisot[:, position] = score_lookup[pair[:, position], position]

    # Base blocks: ordered pairs, both sequences, epigenetic tracks, mismatches and CRISOT.
    blocks = [
        pair.astype(np.float32),
        guide.astype(np.float32),
        off.astype(np.float32),
        epi.reshape(len(frame), -1),
        mismatch,
        crisot,
    ]
    names = (
        [f"pair_{i}" for i in range(DEEP_LENGTH)]
        + [f"guide_{i}" for i in range(DEEP_LENGTH)]
        + [f"off_{i}" for i in range(DEEP_LENGTH)]
        + [f"epi_{i}_{j}" for i in range(DEEP_LENGTH) for j in range(8)]
        + [f"mismatch_{i}" for i in range(DEEP_LENGTH)]
        + [f"crisot_{i}" for i in range(DEEP_LENGTH)]
    )

    # Sum mismatch indicators and CRISOT scores in five windows across the 23 positions.
    summaries: list[np.ndarray] = []
    summary_names: list[str] = []
    for low, high in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 23)):
        summaries.extend(
            [mismatch[:, low:high].sum(1), crisot[:, low:high].sum(1)]
        )
        summary_names.extend(
            [f"mismatch_sum_{low}_{high}", f"crisot_sum_{low}_{high}"]
        )

    # Treat the guide identifier as a categorical feature in the random-split model.
    guide_keys = {
        value: index for index, value in enumerate(sorted(frame.target_dna.unique()))
    }
    guide_id = frame.target_dna.map(guide_keys).to_numpy(np.float32)
    summaries.extend([mismatch.sum(1), crisot.sum(1), guide_id])
    summary_names.extend(["mismatch_total", "crisot_total", "guide_id"])
    blocks.append(np.stack(summaries, axis=1).astype(np.float32))
    names += summary_names

    features = np.concatenate(blocks, axis=1)
    # The first 69 sequence columns and the final guide identifier are categorical.
    categorical = list(range(DEEP_LENGTH * 3)) + [len(names) - 1]
    labels = frame["label"].to_numpy(np.int8)
    return features, labels, names, categorical


def build_external_features(
    frame: pd.DataFrame,
    guide_column: str,
    off_column: str,
    table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Build positional and summary features for SITE-seq and CIRCLE-seq.

    Neither dataset provides epigenetic tracks. SITE-seq yields 222 features.
    CIRCLE-seq includes gapped alignments up to 24 positions and yields 229.
    """
    # Use the longest alignment in the dataset (23 columns for SITE-seq and 24 for CIRCLE-seq).
    length = max(
        int(frame[guide_column].astype(str).str.len().max()),
        int(frame[off_column].astype(str).str.len().max()),
    )
    guide = encode_fixed(frame[guide_column], length, EXTERNAL_ALPHABET)
    off = encode_fixed(frame[off_column], length, EXTERNAL_ALPHABET)
    width = len(EXTERNAL_ALPHABET)
    pair = guide.astype(np.int16) * width + off
    # Flag unequal characters, including one-sided gaps, and record which side has a gap.
    mismatch = (guide != off).astype(np.float32)
    guide_gap = (guide == EXTERNAL_ALPHABET.index("-")).astype(np.float32)
    off_gap = (off == EXTERNAL_ALPHABET.index("-")).astype(np.float32)

    score_lookup = make_crisot_lookup(table, EXTERNAL_ALPHABET, width**2)
    crisot = np.zeros((len(frame), length), dtype=np.float32)
    for position in range(min(20, length)):
        crisot[:, position] = score_lookup[pair[:, position], position]

    # Seven features per alignment column, including the two gap flags.
    blocks = [
        pair.astype(np.float32),
        guide.astype(np.float32),
        off.astype(np.float32),
        mismatch,
        guide_gap,
        off_gap,
        crisot,
    ]
    names = (
        [f"pair_{i}" for i in range(length)]
        + [f"guide_{i}" for i in range(length)]
        + [f"off_{i}" for i in range(length)]
        + [f"mismatch_{i}" for i in range(length)]
        + [f"guide_gap_{i}" for i in range(length)]
        + [f"off_gap_{i}" for i in range(length)]
        + [f"crisot_{i}" for i in range(length)]
    )

    # Sum mismatches, gaps on each side and CRISOT scores within each five-column window.
    summaries: list[np.ndarray] = []
    summary_names: list[str] = []
    for low in range(0, length, 5):
        high = min(low + 5, length)
        summaries.extend(
            [
                mismatch[:, low:high].sum(1),
                guide_gap[:, low:high].sum(1),
                off_gap[:, low:high].sum(1),
                crisot[:, low:high].sum(1),
            ]
        )
        summary_names.extend(
            [
                f"mismatch_sum_{low}_{high}",
                f"guide_gap_sum_{low}_{high}",
                f"off_gap_sum_{low}_{high}",
                f"crisot_sum_{low}_{high}",
            ]
        )

    # Count each of the 36 ordered character pairs across the alignment.
    for pair_code in range(width**2):
        summaries.append((pair == pair_code).sum(1))
        summary_names.append(f"pair_count_{pair_code}")

    # Assign a categorical identifier to each distinct aligned guide string.
    guide_keys = {
        value: index
        for index, value in enumerate(sorted(frame[guide_column].astype(str).unique()))
    }
    summaries.extend(
        [
            mismatch.sum(1),
            guide_gap.sum(1),
            off_gap.sum(1),
            crisot.sum(1),
            frame[guide_column].astype(str).map(guide_keys).to_numpy(),
        ]
    )
    summary_names.extend(
        [
            "mismatch_total",
            "guide_gap_total",
            "off_gap_total",
            "crisot_total",
            "guide_id",
        ]
    )
    blocks.append(np.stack(summaries, axis=1).astype(np.float32))
    names += summary_names

    features = np.concatenate(blocks, axis=1)
    categorical = list(range(length * 3)) + [len(names) - 1]
    labels = frame["label"].to_numpy(np.int8)
    return features, labels, names, categorical


def calculate_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    """Calculate the manuscript metrics from binary labels and prediction scores.

    The threshold (default 0.5) determines the class predictions and confusion
    counts. AUROC and AUPRC use the continuous scores. AUPRC is the trapezoidal
    area under the precision–recall curve.
    """
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    pr_precision, pr_recall, _ = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(auc(pr_recall, pr_precision)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def lightgbm_parameters(scale_pos_weight: float) -> dict[str, object]:
    """Return the LightGBM parameters shared by the three datasets.

    Positive examples receive the specified loss weight. The model uses
    fixed random seeds and one CPU thread.
    """
    return {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.035,
        "num_leaves": 31,
        "max_depth": 8,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.2,
        "lambda_l2": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "verbosity": -1,
        "num_threads": 1,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
    }


def load_dataset(
    name: str, data_directory: Path
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Load the requested dataset, build its features and check the column count."""
    config = CONFIGS[name]
    frame = pd.read_csv(data_directory / str(config["data_file"]))
    table = pd.read_csv(data_directory / "crisot_score_param.csv", index_col=0)
    if name == "deepcrispr":
        arrays = build_deepcrispr_features(frame, table)
    elif name == "site":
        arrays = build_external_features(frame, "on_seq", "off_seq", table)
    else:
        frame["label"] = frame["label"].astype(np.int8)
        arrays = build_external_features(frame, "sgRNA_seq", "off_seq", table)
    if arrays[0].shape[1] != config["features"]:
        raise RuntimeError(
            f"{name}: expected {config['features']} features, got {arrays[0].shape[1]}"
        )
    return arrays


def train_and_evaluate(name: str, data_directory: Path, output_directory: Path) -> dict:
    """Fit the final model and save the held-out scores, metrics and fitted trees."""
    # Defer the import so --check-data can run without macOS libomp.
    import lightgbm as lgb

    config = CONFIGS[name]
    started = time.perf_counter()
    features, labels, feature_names, categorical = load_dataset(name, data_directory)
    # Stratify the 80/20 split by label to preserve the positive fraction.
    indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=SEED
    )

    params = lightgbm_parameters(float(config["scale_pos_weight"]))
    # Fit only on the training partition.
    training_data = lgb.Dataset(
        features[train_indices],
        label=labels[train_indices],
        feature_name=feature_names,
        categorical_feature=categorical,
    )
    model = lgb.train(
        params,
        training_data,
        num_boost_round=int(config["num_boost_round"]),
        callbacks=[lgb.log_evaluation(0)],
    )
    # Score the held-out records using the fitted model.
    probabilities = model.predict(features[test_indices], num_threads=1)
    metrics = calculate_metrics(labels[test_indices], probabilities)

    output_directory.mkdir(parents=True, exist_ok=True)
    model_path = output_directory / f"{name}_lightgbm_model.txt"
    scores_path = output_directory / f"{name}_test_scores.npz"
    result_path = output_directory / f"{name}_metrics.json"
    # Save the model, per-record test scores and JSON summary.
    model.save_model(str(model_path))
    np.savez_compressed(
        scores_path,
        indices=test_indices,
        labels=labels[test_indices],
        probabilities=probabilities,
    )
    result = {
        "dataset": name,
        "algorithm": "LightGBM",
        "rows": int(len(labels)),
        "positives": int(labels.sum()),
        "features": int(features.shape[1]),
        "split": "stratified random 80/20",
        "seed": SEED,
        "num_threads": 1,
        "num_boost_round": int(config["num_boost_round"]),
        "scale_pos_weight": float(config["scale_pos_weight"]),
        "test": metrics,
        "paper_crispr_mbtf": config["paper"],
        "reference_source": (
            "author checkpoint, same test records" if name == "deepcrispr"
            else "paper Table 3, original test records unconfirmed"
        ),
        "elapsed_seconds": float(time.perf_counter() - started),
        "model_file": model_path.name,
        "score_file": scores_path.name,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def select_parameters(name: str, data_directory: Path, output_directory: Path) -> None:
    """Select the tree count and positive-class weight on the inner development split."""
    import lightgbm as lgb

    features, labels, names, categorical = load_dataset(name, data_directory)
    indices = np.arange(len(labels))
    train, _ = train_test_split(indices, test_size=0.2, stratify=labels, random_state=SEED)
    fit, dev = train_test_split(
        train, test_size=0.2, stratify=labels[train], random_state=SEED + 1
    )
    training_data = lgb.Dataset(
        features[fit], label=labels[fit], feature_name=names, categorical_feature=categorical
    )
    validation_data = lgb.Dataset(features[dev], label=labels[dev], reference=training_data)
    weights = (20, 5, 10, 30, 50) if name == "deepcrispr" else (20,)
    candidates = []
    for weight in weights:
        model = lgb.train(
            lightgbm_parameters(weight),
            training_data,
            num_boost_round=1200,
            valid_sets=[validation_data],
            callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
        )
        predictions = model.predict(
            features[dev], num_iteration=model.best_iteration, num_threads=1
        )
        metrics = calculate_metrics(labels[dev], predictions)
        candidates.append({
            "scale_pos_weight": weight,
            "num_boost_round": model.best_iteration,
            "development_auprc": metrics["auprc"],
        })
    selected = max(candidates, key=lambda row: row["development_auprc"])
    result = {
        "dataset": name, "split_seed": SEED, "development_split_seed": SEED + 1,
        "fit_rows": len(fit), "development_rows": len(dev),
        "candidates": candidates, "selected": selected,
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    target = output_directory / f"{name}_selection.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Internal development selection: {selected}; saved to {target}", flush=True)


def validate_files(data_directory: Path, selected: list[str] | None = None) -> None:
    """Check that the selected datasets and the CRISOT score table exist."""
    required = {"crisot_score_param.csv"}
    names = CONFIGS if selected is None else selected
    required.update(str(CONFIGS[name]["data_file"]) for name in names)
    missing = [name for name in sorted(required) if not (data_directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing input files in " + str(data_directory) + ": " + ", ".join(missing)
        )


def main() -> None:
    """Parse the command line and process the selected datasets in sequence."""
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run the fixed LightGBM benchmarks on DeepCRISPR, SITE-seq and CIRCLE-seq."
    )
    parser.add_argument(
        "--dataset",
        choices=("all", "deepcrispr", "site", "circle"),
        default="all",
        help="Dataset to run; default: all.",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=repo_root / "data" / "raw"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=repo_root / "outputs" / "model"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-data",
        action="store_true",
        help="Check that the requested input files exist; use data/prepare.py --check for hashes.",
    )
    mode.add_argument(
        "--select-parameters", action="store_true",
        help="Recompute the paper's internal development selection instead of fitting final models.",
    )
    args = parser.parse_args()
    selected = list(CONFIGS) if args.dataset == "all" else [args.dataset]
    validate_files(args.data_dir, selected)
    if args.check_data:
        print(f"Input files are complete: {args.data_dir}")
        return

    # Process datasets sequentially in all-dataset mode.
    if args.select_parameters:
        for name in selected:
            select_parameters(name, args.data_dir, args.output_dir)
        return
    all_results = [
        train_and_evaluate(name, args.data_dir, args.output_dir) for name in selected
    ]
    if len(all_results) > 1:
        summary_path = args.output_dir / "all_metrics.json"
        summary_path.write_text(
            json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Combined results: {summary_path}")


if __name__ == "__main__":
    main()
