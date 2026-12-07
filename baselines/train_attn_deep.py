"""Frozen DeepCRISPR holdout using the authors' deepCrispr_OT configuration."""

import os
import json
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import train_dipoff_deep as common

from paths import RAW, ASSETS, OUTPUT, check_split

SOURCE = ASSETS / "AttnToMismatch"
OUT = OUTPUT / "AttnToMismatch/deep"
common.OUT = OUT


def load_definitions(filename, scope):
    source = SOURCE / filename
    tree = ast.parse(source.read_text())
    body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), scope)


def official_model(device):
    from torch import cat, transpose
    from torch import nn
    from torch.nn import functional as F
    import math

    scope = dict(
        torch=torch,
        nn=nn,
        np=np,
        F=F,
        copy=copy,
        math=math,
        cat=cat,
        transpose=transpose,
        config=SimpleNamespace(
            seq_len=20, embedding_voca_size=16, embedding_vec_dim=8, dropout=0.1
        ),
        attention_setting=SimpleNamespace(
            d_model=8,
            n_layers=1,
            n_feature_dim=8,
            attention_heads=4,
            attention_dropout=0.0,
            attention_norm=False,
            attention_layer_norm=False,
            cnn_dropout=0.2,
            add_seq_cnn=False,
            add_parallel_cnn=False,
            analysis="deepCrispr",
            output_FF_layers=[100, 2],
        ),
        OT_crispr_attn=SimpleNamespace(device2=device),
    )
    for filename in ("Sublayers.py", "Layers.py", "attention_model.py"):
        load_definitions(filename, scope)
    return scope["get_OT_model"]([(0, 20), None, None], classifier=True).to(device)


def main():
    if (OUT / "result.json").exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "history.json").exists():
        raise RuntimeError("AttnToMismatch training already started")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    if (
        os.environ.get("CRISPR_DEVICE", "cpu") == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA unavailable")
    device = torch.device(os.environ.get("CRISPR_DEVICE", "cpu"))
    datafile = RAW / "deepcrispr.csv"
    frame = pd.read_csv(datafile)
    y = frame.label.to_numpy(dtype=np.int64, copy=True)
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=12345
    )
    check_split("deep", test, y)
    index = np.zeros(256, dtype=np.int64)
    index[np.frombuffer(b"ATCG", dtype=np.uint8)] = np.arange(4)
    tokens = []
    for name in ("target_dna", "off_seq"):
        assert frame[name].str.fullmatch("[ATCG]{23}").all()
        raw = np.frombuffer("".join(frame[name]).encode(), dtype=np.uint8).reshape(
            -1, 23
        )
        tokens.append(index[raw[:, :20]])
    x = torch.from_numpy(4 * tokens[0] + tokens[1]).to(device)
    target = torch.from_numpy(y).to(device)
    positives = train[y[train] == 1]
    negatives = train[y[train] == 0]
    rng = np.random.default_rng(42)
    sampled = np.concatenate(
        (train, rng.choice(positives, len(negatives) - len(positives)))
    )
    model = official_model(device)
    assert model(x[:2]).shape == (2, 2)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.0003, weight_decay=0.0001, betas=(0.9, 0.98), eps=1e-9
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    common.save_json(
        "manifest.json",
        dict(
            dataset="deep",
            model="AttnToMismatch",
            config="authors deepCrispr_OT: length 20, pair tokens in ATCG order, Transformer d_model 8, 4 heads, 1 layer, CNN flags off",
            source_sha256={
                f: common.sha(SOURCE / f)
                for f in (
                    "config.py",
                    "attention_setting.py",
                    "Sublayers.py",
                    "Layers.py",
                    "attention_model.py",
                    "utils.py",
                )
            },
            script_sha256=common.sha(Path(__file__)),
            data_sha256=common.sha(datafile),
            device=str(device),
            max_epochs=200,
            batch_size=200,
            split_seed=12345,
            training_seed=0,
            oversample_seed=42,
            early_stop=dict(patience=10, min_delta=0.0001),
            test_used_during_training=False,
        ),
    )
    np.savez_compressed(
        OUT / "split.npz", train=train, test=test, valid_rows=np.arange(len(y))
    )
    history = []
    best = float("inf")
    wait = 0
    import time

    start = time.perf_counter()
    for epoch in range(1, 201):
        tick = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        order = rng.permutation(sampled)
        for i in range(0, len(order), 200):
            rows = order[i : i + 200]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[rows]), target[rows])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(rows)
        loss = float(total.item() / len(order))
        record = dict(epoch=epoch, seconds=time.perf_counter() - tick, loss=loss)
        history.append(record)
        common.save_json("history.json", history)
        print(json.dumps(record), flush=True)
        if loss < best - 0.0001:
            best, wait = loss, 0
            torch.save(model.state_dict(), OUT / "final.pt")
        else:
            wait += 1
            if wait >= 10:
                break
    elapsed = time.perf_counter() - start
    model.load_state_dict(torch.load(OUT / "final.pt", weights_only=True))
    model.eval()
    with torch.inference_mode():
        p = torch.cat(
            [model(x[rows]).softmax(1)[:, 1].cpu() for rows in np.array_split(test, 60)]
        ).numpy()
    labels = y[test]
    np.savez_compressed(OUT / "test_predictions.npz", rows=test, y=labels, p=p)
    precision, recall, _ = precision_recall_curve(labels, p)
    tn, fp, fn, tp = confusion_matrix(labels, p >= 0.5, labels=[0, 1]).ravel()
    scores = dict(
        auprc=float(auc(recall, precision)),
        ap=float(average_precision_score(labels, p)),
        auroc=float(roc_auc_score(labels, p)),
        f1=float(2 * tp / (2 * tp + fp + fn)),
        precision=float(tp / (tp + fp)) if tp + fp else 0.0,
        recall=float(tp / (tp + fn)),
        accuracy=float((tp + tn) / len(p)),
    )
    common.save_json(
        "result.json",
        dict(
            status="complete",
            epochs=len(history),
            training_seconds=elapsed,
            metrics=scores,
            prediction_sha256=common.sha(OUT / "test_predictions.npz"),
        ),
    )
