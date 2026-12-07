"""Train the released DIPOFF LSTM on the fixed DeepCRISPR holdout once."""

import os
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

from paths import RAW, ASSETS, OUTPUT, check_split

SOURCE = ASSETS / "CRISPR-DIPOFF/RNN Experiments/BEST RNN LSTM GRU Model.ipynb"
OUT = OUTPUT / "CRISPR-DIPOFF/deep"


def save_json(name, value):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (OUT / "result.json").exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "history.json").exists():
        raise RuntimeError("DIPOFF training already started")
    seed = 12345
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if (
        os.environ.get("CRISPR_DEVICE", "cpu") == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA unavailable")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(os.environ.get("CRISPR_DEVICE", "cpu"))
    datafile = RAW / "deepcrispr.csv"
    frame = pd.read_csv(datafile)
    target = frame.label.to_numpy(dtype=np.int64)
    train, test = train_test_split(
        np.arange(len(target)), test_size=0.2, stratify=target, random_state=seed
    )
    check_split("deep", test, target)
    lookup = np.zeros((256, 4), dtype=np.float32)
    lookup[np.frombuffer(b"ATCG", dtype=np.uint8)] = np.eye(4, dtype=np.float32)
    encoded = []
    for col in ("target_dna", "off_seq"):
        assert frame[col].str.fullmatch("[ATCG]{23}").all()
        raw = np.frombuffer("".join(frame[col]).encode(), dtype=np.uint8).reshape(
            -1, 23
        )
        encoded.append(lookup[raw])
    features = torch.from_numpy(np.maximum(*encoded)).to(device)
    y = torch.from_numpy(target).to(device)
    config = dict(
        vocab_size=0,
        emb_size=4,
        hidden_size=512,
        lstm_layers=1,
        bi_lstm=True,
        number_hidder_layers=2,
        dropout_prob=0.4,
        reshape=False,
    )
    cells = json.loads(SOURCE.read_text())["cells"]
    cell = next(
        "".join(c["source"])
        for c in cells
        if "class RNN_Model_Generic" in "".join(c.get("source", []))
    )
    scope = dict(torch=torch, device=device)
    exec(compile(cell, str(SOURCE), "exec"), scope)
    model = scope["RNN_Model_Generic"](config, "LSTM").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    loss_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    neg, pos = train[target[train] == 0], train[target[train] == 1]
    save_json(
        "manifest.json",
        dict(
            model="CRISPR-DIPOFF",
            dataset="deep",
            source_sha256=sha(SOURCE),
            data_sha256=sha(datafile),
            split_seed=seed,
            training_seed=seed,
            device=str(device),
            max_epochs=50,
            batch_size=64,
            learning_rate=0.0001,
            early_stop=dict(patience=10, min_delta=0.0001),
            sampling="32 shuffled negatives and up to 32 positives drawn without replacement within each batch",
            test_used_during_training=False,
        ),
    )
    np.savez_compressed(
        OUT / "split.npz", train=train, test=test, valid_rows=np.arange(len(target))
    )
    best, wait, history = float("inf"), 0, []
    start = time.perf_counter()
    for epoch in range(1, 51):
        tick = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        count = 0
        order = rng.permutation(neg)
        for i in range(0, len(order), 32):
            rows = np.concatenate(
                [rng.choice(pos, 32, replace=False), order[i : i + 32]]
            )
            idx = torch.as_tensor(rows, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(rows)
            count += len(rows)
        epoch_loss = total.item() / count
        record = dict(epoch=epoch, seconds=time.perf_counter() - tick, loss=epoch_loss)
        history.append(record)
        save_json("history.json", history)
        print(json.dumps(record), flush=True)
        if epoch_loss < best - 0.0001:
            best, wait = epoch_loss, 0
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
            [
                model(features[idx]).softmax(1)[:, 1].cpu()
                for idx in np.array_split(test, 60)
            ]
        ).numpy()
    labels = target[test]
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
    save_json(
        "result.json",
        dict(
            status="complete",
            epochs=len(history),
            training_seconds=elapsed,
            metrics=scores,
            prediction_sha256=sha(OUT / "test_predictions.npz"),
        ),
    )
