"""Release layout and checks for the frozen row-wise test split."""

import hashlib
import json
from pathlib import Path

BASELINES = Path(__file__).resolve().parent
ROOT = BASELINES.parent
RAW = ROOT / "data" / "raw"
ASSETS = ROOT / "data" / "external"
OUTPUT = ROOT / "outputs" / "baselines"
DATASETS = {
    "deep": ("deepcrispr.csv", "target_dna"),
    "site": ("site_seq.csv", "on_seq"),
    "circle": ("circle_seq.csv", "sgRNA_seq"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_split(dataset, rows, labels):
    """Verify ordered test row numbers and matching labels independently."""
    hashes = json.loads((BASELINES / "split_hashes.json").read_text())
    candidate = [
        hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
        hashlib.sha256(labels[rows].astype("i1").tobytes()).hexdigest(),
    ]
    if candidate != hashes[dataset]:
        raise ValueError(
            f"{dataset}: test rows/labels differ from the published split."
        )
