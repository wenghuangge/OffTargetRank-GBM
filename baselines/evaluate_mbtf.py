#!/usr/bin/env python3
"""使用作者官方checkpoint精确复现CRISPR-MBTF的DeepCRISPR指标。

本程序保持作者Notebook中的三分支编码顺序、模型结构、随机种子12345、
分层80/20按行拆分和0.5分类阈值。它不重新训练模型，而是加载作者公开的
``MBTF_best_model.pth``，在论文对应的20%测试集上重新推理并计算六项指标。

为降低本地资源占用，PyTorch和底层数值库均限制为单CPU线程。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

# 必须在导入NumPy和PyTorch前设置线程环境变量，避免底层库占满CPU。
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
    """固定Python、NumPy和PyTorch随机状态，并限制PyTorch为单线程。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def encoding_a(sgrna: str, target: str) -> np.ndarray:
    """构造作者A分支的8×序列长度配对编码。

    前4行表示A/T/C/G，第5和第6行表示两侧bulge，第7行表示错配，
    第8行表示PAM区域。该实现保持作者公开Notebook的数值规则。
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
    """构造作者B分支的12×序列长度序列与表观遗传编码。"""
    # 严格保持作者Notebook的参数顺序：target_epi_1..4后接off_epi_1..4。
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

    # 作者代码按相邻输入两两配对，形成4行表观遗传比较信号。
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
    """构造作者C分支的9×序列长度编码：A分支8行加CRISOT分数1行。"""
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
    """按作者三分支格式即时编码DeepCRISPR样本。"""

    def __init__(self, frame: pd.DataFrame, scores: pd.DataFrame):
        """保存样本表、CRISOT参数表以及8个表观遗传字段名。"""
        self.frame = frame.reset_index(drop=True)
        self.scores = scores
        self.epi_cols = [f"target_epi_{i}" for i in range(1, 5)] + [
            f"off_epi_{i}" for i in range(1, 5)
        ]

    def __len__(self) -> int:
        """返回数据集样本数。"""
        return len(self.frame)

    def __getitem__(self, idx: int):
        """返回单个样本的A/B/C三分支输入及二分类标签。"""
        row = self.frame.iloc[idx]
        sgrna, target = row["target_dna"], row["off_seq"]
        epi = [row[c] for c in self.epi_cols]
        return [
            encoding_a(sgrna, target),
            encoding_b(sgrna, target, *epi),
            encoding_c(sgrna, target, self.scores),
        ], int(row["label"])


def collate(batch):
    """将一批可变长度样本补齐并转换成PyTorch张量。"""
    labels = torch.tensor([x[1] for x in batch], dtype=torch.int64)
    result = []
    for branch in range(3):
        seqs = [x[0][branch] for x in batch]
        max_len = max(x.shape[1] for x in seqs)
        padded = [np.pad(x, ((0, 0), (0, max_len - x.shape[1]))).T for x in seqs]
        result.append(torch.from_numpy(np.asarray(padded, dtype=np.float32)))
    return result, labels


class PositionalEncoding(nn.Module):
    """作者Transformer使用的固定正弦/余弦位置编码。"""

    def __init__(self, d_model: int, max_len: int = 5000):
        """预先生成最大长度范围内的位置向量并注册为非训练参数。"""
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
        """将位置编码加到投影后的序列表示上。"""
        return x + self.pe[:, : x.size(1), :]


class SequenceTransformer(nn.Module):
    """单个输入分支的两层Transformer编码器。"""

    def __init__(self, input_dim: int):
        """把输入通道投影到128维，并建立两层四头Transformer。"""
        super().__init__()
        self.input_proj = nn.Linear(input_dim, 128)
        self.pos_encoder = PositionalEncoding(128)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=512, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x):
        """投影输入、加入位置编码，并对序列位置做平均池化。"""
        return self.transformer(self.pos_encoder(self.input_proj(x))).mean(dim=1)


class CrisprMBTF(nn.Module):
    """CRISPR-MBTF三分支Transformer、注意力融合和二分类头。"""

    def __init__(self):
        """建立8、12和9通道分支，以及分支注意力与二分类网络。"""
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
        """编码三个分支，计算分支注意力权重并输出二分类logits。"""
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
    """在指定数据上推理并计算论文使用的六项评价指标。"""
    # 评估阶段关闭Dropout和梯度计算，降低内存与计算开销。
    model.eval()
    labels, probs = [], []
    with torch.inference_mode():
        for inputs, y in loader:
            score = F.softmax(model([x.to(device) for x in inputs]), dim=1)[:, 1]
            probs.extend(score.cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())
    y = np.asarray(labels)
    p = np.asarray(probs)
    # 与作者评估保持一致，使用概率严格大于0.5作为阳性判断。
    pred = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    pr_precision, pr_recall, _ = precision_recall_curve(y, p)
    # 可选保存逐样本标签和概率，便于和我们的模型进行配对bootstrap。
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
    """读取本目录中的数据和checkpoint，执行测试集或全数据推理。"""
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
        help="只检查数据和checkpoint是否存在，不执行模型推理。",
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

    # 在加载大型模型前先检查所有输入文件，给出清晰的缺失文件信息。
    required = [
        args.data_dir / "deepcrispr.csv",
        args.data_dir / "crisot_score_param.csv",
        args.checkpoint,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少复现文件：" + ", ".join(missing))
    from paths import sha256

    if (
        sha256(args.checkpoint)
        != "26d7100b4e39d2f9bb3c99ab8257cb8e7b6873c1a7c606a79ed95164b8cafbc0"
    ):
        raise ValueError("Checkpoint SHA-256 differs from the official weight.")
    if args.check_files:
        print("数据、CRISOT参数和官方checkpoint均已就绪。")
        return

    set_seed(12345)
    data = pd.read_csv(args.data_dir / "deepcrispr.csv")
    scores = pd.read_csv(args.data_dir / "crisot_score_param.csv", index_col=0)
    # validation严格重建论文的分层80/20测试集；all用于导出全数据预测。
    if args.scope == "validation":
        _, selected = train_test_split(
            data, test_size=0.2, stratify=data["label"], random_state=12345
        )
        check_split("deep", selected.index.to_numpy(), data["label"].to_numpy())
    else:
        selected = data
    # 不打乱测试顺序且不启用多进程DataLoader，保证索引稳定并控制资源。
    loader = DataLoader(
        EncodedDataset(selected, scores),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    device = torch.device(args.device)
    model = CrisprMBTF().to(device)
    # 加载作者官方权重；strict=True可检测模型结构或参数名称是否不一致。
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
