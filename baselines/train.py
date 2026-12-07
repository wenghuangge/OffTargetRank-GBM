"""Run a same-split baseline. Run one model / dataset at a time."""

import argparse
import importlib
import os

from paths import DATASETS, OUTPUT, RAW, check_split
from prepare_sources import prepare

MODELS = {
    "CRISPR-IP": ("train_ip", ("deep", "site", "circle")),
    "CnnCrispr": ("train_cnncrispr", ("deep", "site", "circle")),
    "CNN_std": ("train_cnnstd", ("deep", "site", "circle")),
    "CRISPR-Net": ("train_net", ("site", "circle")),
    "R-CRISPR": ("train_rcrispr", ("site", "circle")),
    "DeepCRISPR": ("train_deepcrispr", ("deep",)),
    "AttnToMismatch": ("train_attn_deep", ("deep",)),
    "CRISPR-DIPOFF": ("train_dipoff_deep", ("deep",)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify source files and frozen data split, then exit",
    )
    args = parser.parse_args()
    module, datasets = MODELS[args.model]
    if args.dataset not in datasets:
        parser.error(f'{args.model} was compared on: {", ".join(datasets)}')
    os.environ["CRISPR_DEVICE"] = args.device
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        os.environ[var] = "1"
    prepare(args.model, check_only=True)
    if args.check_only:
        import numpy as np
        import pandas as pd
        from sklearn.model_selection import train_test_split

        filename, _ = DATASETS[args.dataset]
        file = RAW / filename
        y = pd.read_csv(file, usecols=["label"]).label.to_numpy()
        train, test = train_test_split(
            np.arange(len(y)), test_size=0.2, stratify=y, random_state=12345
        )
        check_split(args.dataset, test, y)
        print(
            f"{args.dataset}: {len(train)} training rows, {len(test)} test rows; test positives={int(y[test].sum())} (before model-specific filtering)"
        )
        return
    adapter = importlib.import_module(module)
    if args.model in ("AttnToMismatch", "CRISPR-DIPOFF"):
        adapter.main()
        return
    if args.model == "CRISPR-IP":
        adapter.run(args.dataset)
        return
    import train_net as runner

    if args.dataset == "deep" and args.model in ("CNN_std", "CnnCrispr"):
        runner.EXTRA_MANIFEST["scope"] = "frozen DeepCRISPR random holdout"
    if args.model == "CnnCrispr" and args.dataset == "deep":
        from glove import fit_glove

        adapter.embedding = OUTPUT / args.model / args.dataset / "glove_train_only.csv"
        runner.PREPARE = fit_glove
        runner.EXTRA_MANIFEST.update(
            embedding_provenance="GloVe fitted on training rows only, 16 tokens, 100 dimensions, window 5, 10000 AdaGrad steps",
            implementation_origin="official classification architecture with train-only GloVe",
        )
    runner.run(args.dataset)


if __name__ == "__main__":
    main()
