#!/usr/bin/env python3
"""Recompute CRISPR-MBTF metrics on DeepCRISPR from the authors' checkpoint.

The encoder, three-branch architecture and test split follow the authors' notebook.
The default run loads MBTF_best_model.pth and evaluates six metrics on the
stratified 20% test split (seed 12345), using 0.5 as the classification threshold.

PyTorch uses one CPU thread, and the numerical libraries default to one thread.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

# Set thread limits before importing NumPy and PyTorch.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch and limit PyTorch to one CPU thread."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def encoding_a(sgrna: str, target: str) -> np.ndarray:
    """Encode each alignment column using the eight channels of branch A.

    Rows 1–4 encode A/T/C/G, rows 5–6 distinguish the two sides of a gap,
    row 7 flags a mismatch and row 8 marks the PAM.
    """
    valid = {"A", "T", "C", "G"}
    sgrna = "".join(c if c in valid else "-" for c in sgrna)
    target = "".join(c if c in valid else "-" for c in target)
    n = max(len(sgrna), len(target))
    sgrna += "-" * (n - len(sgrna))
    target += "-" * (n - len(target))
    out = np.zeros((8, n), dtype=np.float32)
    nt = {"A": 0, "T": 1, "C": 2, "G": 3}
    for i, (r, d) in enumerate(zip(sgrna, target)):
        if r == d and r != "-":
            out[nt[r], i] = -1
            out[4:6, i] = 1
        elif r != d and r != "-" and d != "-":
            out[nt[r], i] = 1
            out[nt[d], i] = 1
            out[6, i] = 1
        elif r == "-" and d != "-":
            out[nt[d], i] = 1
            out[4, i] = 1
        elif d == "-" and r != "-":
            out[nt[r], i] = 1
            out[5, i] = 1
        if n - 3 <= i < n:
            out[7, i] = 1
    return out


def encoding_b(sgrna: str, target: str, *epi: str) -> np.ndarray:
    """Encode sequence pairs and epigenetic signals in the 12 channels of branch B."""
    # Preserve the notebook's channel order: target_epi_1..4, followed by off_epi_1..4.
    valid = {"A", "T", "C", "G"}
    sgrna = "".join(c if c in valid else "-" for c in sgrna)
    target = "".join(c if c in valid else "-" for c in target)
    n = max(len(sgrna), len(target))
    sgrna += "-" * (n - len(sgrna))
    target += "-" * (n - len(target))
    out = np.zeros((12, n), dtype=np.float32)
    nt = {"A": 0, "T": 1, "C": 2, "G": 3}
    for i, (r, d) in enumerate(zip(sgrna, target)):
        if r == d and r != "-":
            out[nt[r], i] = -1
            out[4:6, i] = 1
        elif r != d and r != "-" and d != "-":
            out[nt[r], i] = 1
            out[nt[d], i] = 1
            out[6, i] = 1
        elif r == "-" and d != "-":
            out[nt[d], i] = 1
            out[4, i] = 1
        elif d == "-" and r != "-":
            out[nt[r], i] = 1
            out[5, i] = 1
        if n - 3 <= i < n + 3:
            out[7, i] = 1

    # The notebook compares adjacent input tracks to produce four additional channels.
    pairs = [(epi[0], epi[1]), (epi[2], epi[3]), (epi[4], epi[5]), (epi[6], epi[7])]
    for row, (target_epi, sgrna_epi) in enumerate(pairs, start=8):
        target_epi = str(target_epi).upper()
        sgrna_epi = str(sgrna_epi).upper()
        original_target_len = len(target_epi)
        original_sgrna_len = len(sgrna_epi)
        a = [("A" if c == "A" else "N") for c in target_epi]
        b = [("A" if c == "A" else "N") for c in sgrna_epi]
        a = (a + ["N"] * n)[:n]
        b = (b + ["N"] * n)[:n]
        out[row] = [
            (
                -1
                if i >= original_target_len or i >= original_sgrna_len
                else int(a[i] == b[i])
            )
            for i in range(n)
        ]
    return out


def encoding_c(sgrna: str, target: str, scores: pd.DataFrame) -> np.ndarray:
    """Append one row of CRISOT scores to the eight branch A channels."""
    base = encoding_a(sgrna, target)
    n = base.shape[1]
    out = np.zeros((9, n), dtype=np.float32)
    out[:8] = base
    valid = {"A", "T", "C", "G"}
    sgrna = "".join(c if c in valid else "-" for c in sgrna)
    target = "".join(c if c in valid else "-" for c in target)
    sgrna += "-" * (n - len(sgrna))
    target += "-" * (n - len(target))
    for i, (r, d) in enumerate(zip(sgrna, target)):
        if i < 20:
            try:
                out[8, i] = scores.loc[r + d, f"Pos_{i + 1}"]
            except KeyError:
                pass
    return out


class EncodedDataset(Dataset):
    """Encode the three CRISPR-MBTF inputs for each DeepCRISPR record on demand."""

    def __init__(self, frame: pd.DataFrame, scores: pd.DataFrame):
        """Store the records, the CRISOT score table and the eight epigenetic column names."""
        self.frame = frame.reset_index(drop=True)
        self.scores = scores
        self.epi_cols = [f"target_epi_{i}" for i in range(1, 5)] + [
            f"off_epi_{i}" for i in range(1, 5)
        ]

    def __len__(self) -> int:
        """Return the number of candidate records."""
        return len(self.frame)

    def __getitem__(self, idx: int):
        """Return the three branch inputs and the binary label for one record."""
        row = self.frame.iloc[idx]
        sgrna, target = row["target_dna"], row["off_seq"]
        epi = [row[c] for c in self.epi_cols]
        return [
            encoding_a(sgrna, target),
            encoding_b(sgrna, target, *epi),
            encoding_c(sgrna, target, self.scores),
        ], int(row["label"])


def collate(batch):
    """Pad each branch to its longest sequence in the batch and return PyTorch tensors."""
    labels = torch.tensor([x[1] for x in batch], dtype=torch.int64)
    result = []
    for branch in range(3):
        seqs = [x[0][branch] for x in batch]
        max_len = max(x.shape[1] for x in seqs)
        padded = [np.pad(x, ((0, 0), (0, max_len - x.shape[1]))).T for x in seqs]
        result.append(torch.from_numpy(np.asarray(padded, dtype=np.float32)))
    return result, labels


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding from the authors' Transformer."""

    def __init__(self, d_model: int, max_len: int = 5000):
        """Precompute positional vectors and register them as a buffer."""
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """Add positional vectors to the projected sequence."""
        return x + self.pe[:, : x.size(1), :]


class SequenceTransformer(nn.Module):
    """Two-layer Transformer encoder for one input branch."""

    def __init__(self, input_dim: int):
        """Project the inputs to 128 dimensions and build two layers with four heads each."""
        super().__init__()
        self.input_proj = nn.Linear(input_dim, 128)
        self.pos_encoder = PositionalEncoding(128)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=512, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x):
        """Encode the projected inputs and average over sequence positions."""
        return self.transformer(self.pos_encoder(self.input_proj(x))).mean(dim=1)


class CrisprMBTF(nn.Module):
    """Three Transformer branches with attention-based fusion and a binary classifier."""

    def __init__(self):
        """Build the 8-, 12- and 9-channel branches, attention layer and classifier."""
        super().__init__()
        self.transformer_branches = nn.ModuleList(
            [SequenceTransformer(x) for x in (8, 12, 9)]
        )
        self.attention_projection = nn.Linear(128, 64)
        self.attention_context_vector = nn.Linear(64, 1, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 2)
        )

    def forward(self, inputs):
        """Combine branch representations by attention and return the two class logits."""
        features = torch.stack(
            [m(x) for m, x in zip(self.transformer_branches, inputs)], dim=1
        )
        weights = F.softmax(
            self.attention_context_vector(
                torch.tanh(self.attention_projection(features))
            ).squeeze(-1),
            dim=1,
        )
        return self.classifier(torch.sum(features * weights.unsqueeze(-1), dim=1))


def evaluate(model, loader, device, rows, prediction_path: Path | None = None):
    """Compute the six evaluation metrics used in the CRISPR-MBTF paper."""
    # Disable dropout and gradient tracking for inference.
    model.eval()
    labels, probs = [], []
    with torch.inference_mode():
        for inputs, y in loader:
            score = F.softmax(model([x.to(device) for x in inputs]), dim=1)[:, 1]
            probs.extend(score.cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())
    y = np.asarray(labels)
    p = np.asarray(probs)
    # The authors' decision rule uses a strict threshold: p > 0.5.
    pred = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    pr_precision, pr_recall, _ = precision_recall_curve(y, p)
    # Save per-record labels and scores for paired bootstrap comparisons if requested.
    if prediction_path is not None:
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prediction_path, rows=rows, y=y, p=p)
    return {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": (
            float(2 * precision * recall / (precision + recall))
            if precision + recall
            else 0.0
        ),
        "auroc": float(roc_auc_score(y, p)),
        "auprc_trapezoid": float(auc(pr_recall, pr_precision)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    """Evaluate the released checkpoint on the held-out split or the full dataset."""
    from paths import RAW, ASSETS, OUTPUT, check_split

    outdir = OUTPUT / "CRISPR-MBTF" / "deep"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=RAW)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ASSETS / "MBTF_best_model.pth",
    )
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--output",
        type=Path,
        default=outdir / "metrics.json",
    )
    parser.add_argument("--scope", choices=("validation", "all"), default="validation")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--check-files",
        action="store_true",
        help="Check the input files and checkpoint hash, then exit before inference.",
    )
    args = parser.parse_args()
    if args.scope == "all" and args.output == outdir / "metrics.json":
        args.output = outdir / "all_metrics.json"
    if args.predictions is None:
        args.predictions = outdir / (
            "test_predictions.npz"
            if args.scope == "validation"
            else "all_predictions.npz"
        )

    # Report all missing inputs together before loading the checkpoint.
    required = [
        args.data_dir / "deepcrispr.csv",
        args.data_dir / "crisot_score_param.csv",
        args.checkpoint,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing))
    from paths import sha256

    if (
        sha256(args.checkpoint)
        != "26d7100b4e39d2f9bb3c99ab8257cb8e7b6873c1a7c606a79ed95164b8cafbc0"
    ):
        raise ValueError("Checkpoint SHA-256 differs from the official weight.")
    if args.check_files:
        print("Dataset and CRISOT score table found. Official checkpoint hash verified.")
        return

    set_seed(12345)
    data = pd.read_csv(args.data_dir / "deepcrispr.csv")
    scores = pd.read_csv(args.data_dir / "crisot_score_param.csv", index_col=0)
    # "validation" selects the held-out 20%; "all" exports predictions for every row.
    if args.scope == "validation":
        _, selected = train_test_split(
            data, test_size=0.2, stratify=data["label"], random_state=12345
        )
        check_split("deep", selected.index.to_numpy(), data["label"].to_numpy())
    else:
        selected = data
    # Keep test records in split order and load them in the current process.
    loader = DataLoader(
        EncodedDataset(selected, scores),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    device = torch.device(args.device)
    model = CrisprMBTF().to(device)
    # Strict loading checks that the parameter names and shapes match the checkpoint.
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    metrics = evaluate(
        model, loader, device, selected.index.to_numpy(), args.predictions
    )
    metrics.update(
        {
            "seed": 12345,
            "device": args.device,
            "scope": args.scope,
            "checkpoint": args.checkpoint.name,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
