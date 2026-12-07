"""Reproduce one predeclared feature comparison or grouped validation setting."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from protocols import (
    ROOT,
    benchmark,
    build_features,
    load_inputs,
    row_keys,
    select_folds,
    variants_for,
)


def fit_tree(features, y, guides, fold, names, categorical, dataset, seed):
    import lightgbm as lgb

    train, test, fit, dev = fold
    config = benchmark.CONFIGS[dataset]
    rounds = int(config["num_boost_round"])
    params = benchmark.lightgbm_parameters(config["scale_pos_weight"])
    params.update(seed=seed, feature_fraction_seed=seed, bagging_seed=seed, num_threads=1)

    def dataset_for(rows, **kw):
        return lgb.Dataset(
            features[rows], label=y[rows], categorical_feature=categorical, feature_name=names, **kw
        )

    if dev is not None:
        # The restricted-support and coordinate controls select the round count
        # using AP averaged over validation guides, then refit on the outer training fold.
        partitions = [np.flatnonzero(guides[dev] == g) for g in np.unique(guides[dev])]
        positive = [ix for ix in partitions if y[dev][ix].sum()]

        def macro_ap(scores, validation):
            labels = validation.get_label()
            return (
                "macro_ap",
                float(
                    np.mean([average_precision_score(labels[ix], scores[ix]) for ix in positive])
                ),
                True,
            )

        inner = dataset_for(fit)
        validation = dataset_for(dev, reference=inner)
        selected = lgb.train(
            {**params, "metric": "None"},
            inner,
            num_boost_round=1200,
            valid_sets=[validation],
            feval=macro_ap,
            callbacks=[lgb.early_stopping(70, first_metric_only=True, verbose=False)],
        )
        rounds = selected.best_iteration
        del selected, validation, inner
    model = lgb.train(params, dataset_for(train), num_boost_round=rounds)
    return model.predict(features[test], num_threads=1), rounds


def fit_net(net, features, y, fold):
    train, test, _, _ = fold
    net.tf.keras.backend.clear_session()
    net.tf.keras.utils.set_random_seed(123)
    model = net.build()
    early = net.tf.keras.callbacks.EarlyStopping(
        monitor="loss", min_delta=0.0001, patience=10, restore_best_weights=True
    )
    history = model.fit(
        net.ds(features[train], y[train].astype(np.float32), True),
        epochs=100,
        callbacks=[early],
        verbose=0,
    )
    return model.predict(net.ds(features[test]), verbose=0).ravel(), len(history.epoch)


def evaluate(rows, aggregate_pairs):
    if aggregate_pairs:
        rows = rows.groupby("pair", sort=True).agg(
            guide=("guide", "first"),
            label=("label", "first"),
            n_labels=("label", "nunique"),
            score=("score", "mean"),
        )
        if rows.n_labels.max() != 1:
            raise ValueError("A retained sequence pair has conflicting labels")
    y = rows.label.to_numpy()
    p = rows.score.to_numpy()
    result = benchmark.calculate_metrics(y, p)
    result.update(
        n=len(rows),
        positives=int(y.sum()),
        guides=int(rows.guide.nunique()),
        ap=float(average_precision_score(y, p)),
    )
    per_guide = {}
    for guide, group in rows.groupby("guide", sort=True):
        y = group.label.to_numpy()
        p = group.score.to_numpy()
        if not y.sum():
            continue
        entry = {"ap": float(average_precision_score(y, p))}
        for k in (20, 50):
            limit = min(k, len(p))
            boundary = np.partition(p, -limit)[-limit]
            above = p > boundary
            tied = p == boundary
            hits = y[above].sum() + (limit - above.sum()) * y[tied].mean()
            entry[f"recall_at_{k}"] = float(hits / y.sum())
        per_guide[str(guide)] = entry
    for metric in ("ap", "recall_at_20", "recall_at_50"):
        result[f"macro_{metric}"] = float(np.mean([r[metric] for r in per_guide.values()]))
    result["guides_with_positives"] = len(per_guide)
    return result, per_guide


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=("ablation", "unseen", "transfer", "overlap", "support", "coordinates")
    )
    parser.add_argument("--dataset", choices=tuple(benchmark.CONFIGS), required=True)
    parser.add_argument("--variant", help="Feature configuration; omit to list available choices")
    parser.add_argument("--seed", type=int, help="Training seed; split seeds are fixed")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--external", type=Path, default=ROOT / "data/external/GUIDEseq_test.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/experiments")
    parser.add_argument("--run", action="store_true", help="Train; default is a fold count check")
    args = parser.parse_args()
    support = {
        "unseen": ("site", "circle"),
        "transfer": ("site",),
        "support": ("site",),
        "coordinates": ("circle",),
        "overlap": ("circle",),
    }
    if args.task in support and args.dataset not in support[args.task]:
        parser.error(f"{args.task} supports {', '.join(support[args.task])}")
    variants = variants_for(args.task, args.dataset)
    if args.variant is None:
        parser.exit(message="Available variants: " + ", ".join(variants) + "\n")
    if args.variant not in variants:
        parser.error("Expected variant: " + ", ".join(variants))
    if args.seed is None:
        args.seed = 123 if args.variant == "CRISPR-Net" else 12345
    seeds = (123,) if args.variant == "CRISPR-Net" else (12345,)
    if args.task == "overlap" or (args.task == "ablation" and args.dataset == "deepcrispr"):
        seeds = (12345, 23456, 34567)
    if args.seed not in seeds:
        parser.error(f"Manuscript training seed(s): {seeds}")
    return args


def input_checksums(args):
    names = ["crisot_score_param.csv", benchmark.CONFIGS[args.dataset]["data_file"]]
    if args.task == "transfer":
        names.extend(benchmark.CONFIGS[key]["data_file"] for key in ("deepcrispr", "circle"))
    paths = {name: args.data_dir / name for name in names}
    if args.task == "transfer":
        paths["GUIDEseq_test.csv"] = args.external
    hashes = {}
    for key, path in paths.items():
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[key] = digest.hexdigest()
    return hashes


def main():
    args = arguments()
    frame, col, boundary = load_inputs(args.task, args.dataset, args.data_dir, args.external)
    folds = select_folds(args.task, args.variant, frame, col, boundary, args.seed)
    guides, pairs, _ = row_keys(frame, col)
    y = frame.label.to_numpy(np.int8)
    counts = [
        {
            "train": len(tr),
            "test": len(te),
            "test_positives": int(y[te].sum()),
            "test_guides": int(np.unique(guides[te]).size),
        }
        for tr, te, _, _ in folds
    ]
    print(json.dumps(counts), flush=True)
    if not args.run:
        return
    out = args.output_dir / args.task / args.dataset / args.variant / str(args.seed)
    if out.exists():
        raise SystemExit(f"Result already exists: {out}. Choose a new --output-dir to repeat.")
    out.parent.mkdir(parents=True, exist_ok=True)
    checksums = input_checksums(args)
    net = None
    names, categorical = [], []
    if args.variant == "CRISPR-Net":
        sys.path.insert(0, str(ROOT / "baselines"))
        import train_net as net

        features, valid = net.encode(frame, col)
        np.testing.assert_array_equal(valid, np.arange(len(frame)))
    else:
        table = pd.read_csv(args.data_dir / "crisot_score_param.csv", index_col=0)
        features, names, categorical = build_features(
            args.task, args.dataset, args.variant, frame, col, table
        )
    # Publish each condition as one complete directory, without treating partial
    # outputs from interrupted runs as finished results.
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp) / "result"
        work.mkdir()
        all_rows, predictions = [], []
        for i, fold in enumerate(folds):
            print(
                f"Training {args.task}/{args.dataset}/{args.variant} fold {i+1}/{len(folds)}",
                flush=True,
            )
            if net is None:
                pred, rounds = fit_tree(
                    features, y, guides, fold, names, categorical, args.dataset, args.seed
                )
            else:
                pred, rounds = fit_net(net, features, y, fold)
            test = fold[1]
            if pred.shape != test.shape or not np.isfinite(pred).all():
                raise ValueError("Invalid predictions")
            counts[i]["rounds"] = rounds
            all_rows.append(test)
            predictions.append(pred)
            np.savez_compressed(
                work / f"fold_{i}.npz",
                train=fold[0],
                test=test,
                origin_test=frame.origin_row.to_numpy()[test],
                y=y[test],
                p=pred,
            )
        selected = np.concatenate(all_rows)
        if len(np.unique(selected)) != len(selected):
            raise ValueError("Repeated test rows across folds")
        pooled = pd.DataFrame(
            {
                "guide": guides[selected],
                "pair": pairs[selected],
                "label": y[selected],
                "score": np.concatenate(predictions),
            }
        )
        metrics, per_guide = evaluate(pooled, args.task in ("unseen", "transfer", "coordinates"))
        report = {
            "task": args.task,
            "dataset": args.dataset,
            "variant": args.variant,
            "seed": args.seed,
            "inputs_sha256": checksums,
            "features": names,
            "folds": counts,
            "metrics": metrics,
            "per_guide": per_guide,
        }
        (work / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        work.rename(out)
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
