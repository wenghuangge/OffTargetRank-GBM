#!/usr/bin/env python3
"""Train CRISPR-IP on the frozen DeepCRISPR, SITE-seq or CIRCLE-seq split.

Official topology, Adam defaults, 500-epoch cap, batch4000 and training-loss
early stopping are retained. NHWC Conv2D plus explicit permutations replace
the original NCHW convolution for CPU/Keras3 compatibility. No test data is
passed to fit or used for early stopping. This is a new-split reproduction,
not a promise to recover the original paper's numerical results.
"""
import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
):
    os.environ[key] = "1"
if os.environ.get("CRISPR_DEVICE", "cpu") == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import argparse, gc, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    auc,
    roc_auc_score,
    confusion_matrix,
)

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
if os.environ.get("CRISPR_DEVICE", "cpu") == "cuda":
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("Requested GPU but TensorFlow cannot see a GPU.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
from paths import DATASETS, ROOT, RAW, ASSETS, OUTPUT, check_split

SOURCE = ASSETS / "CRISPR-IP"


def dump(p, d):
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
    q.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    pr, re, _ = precision_recall_curve(y, p)
    return dict(
        n=len(y),
        positive=int(y.sum()),
        auprc=float(auc(re, pr)),
        ap=float(average_precision_score(y, p)),
        auroc=float(roc_auc_score(y, p)),
        accuracy=float((tn + tp) / len(y)),
        precision=float(tp / (tp + fp)) if tp + fp else 0.0,
        recall=float(tp / (tp + fn)),
        f1=float(2 * tp / (2 * tp + fp + fn)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        threshold=0.5,
    )


def encode(frame, col):
    g = frame[col].astype(str).str.upper().str.replace("_", "-", regex=False).tolist()
    o = (
        frame.off_seq.astype(str)
        .str.upper()
        .str.replace("_", "-", regex=False)
        .tolist()
    )
    pairs = []
    valid = []
    for i, (a, b) in enumerate(zip(g, o)):
        a = a[:-3] + b[-3] + a[-2:]
        if len(a) > 24 or len(b) > 24 or set(a + b) - set("ATGC-"):
            continue
        valid.append(i)
        pairs.append((a.rjust(24, "-"), b.rjust(24, "-")))
    spec = importlib.util.spec_from_file_location(
        "official_encoding", SOURCE / "codes/encoding.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    alphabet = "ATGC-"
    lut = np.empty((5, 5, 6), np.float32)
    for a in range(5):
        for b in range(5):
            lut[a, b] = mod.my_encode_on_off_dim(alphabet[a] * 24, alphabet[b] * 24)[
                0, :6
            ]
    index = {x: i for i, x in enumerate(alphabet)}
    rawg = np.frombuffer("".join(a for a, b in pairs).encode(), dtype=np.uint8).reshape(
        -1, 24
    )
    rawo = np.frombuffer("".join(b for a, b in pairs).encode(), dtype=np.uint8).reshape(
        -1, 24
    )
    lookup = np.zeros(256, np.int8)
    for a, i in index.items():
        lookup[ord(a)] = i
    x = np.zeros((len(pairs), 1, 24, 7), np.float32)
    x[:, 0, :, :6] = lut[lookup[rawg], lookup[rawo]]
    x[:, 0, -3:, 6] = 1
    for j in np.unique(np.linspace(0, len(pairs) - 1, 50, dtype=int)):
        np.testing.assert_array_equal(x[j, 0], mod.my_encode_on_off_dim(*pairs[j]))
    return x, np.array(valid, dtype=np.int64)


def model():
    L = tf.keras.layers
    init = tf.keras.initializers.VarianceScaling(mode="fan_avg", distribution="uniform")
    inp = L.Input(shape=(1, 24, 7))
    x = L.Permute((2, 3, 1))(inp)
    x = L.Conv2D(
        60,
        (1, 7),
        padding="valid",
        data_format="channels_last",
        kernel_initializer=init,
    )(x)
    x = L.Reshape((24, 60))(x)
    # Original pooling treats the 24 positions as channels and pools 60 features.
    a = L.AveragePooling1D(pool_size=2, data_format="channels_first")(x)
    b = L.MaxPool1D(pool_size=2, data_format="channels_first")(x)
    x = L.Bidirectional(
        L.LSTM(30, return_sequences=True, dropout=0.25, kernel_initializer=init)
    )(L.Concatenate(axis=-1)([a, b]))
    x = L.Attention()([x, x])
    x = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPool1D()(x)])
    x = L.Flatten()(x)
    x = L.BatchNormalization()(
        L.Dense(200, activation="relu", kernel_initializer=init)(x)
    )
    x = L.Dense(100, activation="relu", kernel_initializer=init)(x)
    x = L.Dropout(0.9)(x)
    out = L.Dense(2, activation="softmax", kernel_initializer=init)(x)
    m = tf.keras.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return m


def dataset(x, y=None, training=False):
    d = tf.data.Dataset.from_tensor_slices(x if y is None else (x, y))
    if training:
        d = d.shuffle(len(x), seed=123, reshuffle_each_iteration=True)
    d = d.batch(4000)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    options.experimental_deterministic = True
    return d.with_options(options)


class Progress(tf.keras.callbacks.Callback):
    def __init__(self, out):
        super().__init__()
        self.out = out
        self.records = []
        self.start = time.perf_counter()

    def on_epoch_begin(self, epoch, logs=None):
        self.tick = time.perf_counter()

    def on_train_batch_end(self, batch, logs=None):
        if not self.records and batch in (0, 4):
            print(
                "first_epoch_batch",
                batch,
                "elapsed",
                round(time.perf_counter() - self.tick, 2),
                flush=True,
            )

    def on_epoch_end(self, epoch, logs=None):
        r = {
            "epoch": epoch + 1,
            "seconds": time.perf_counter() - self.tick,
            **{k: float(v) for k, v in logs.items()},
        }
        self.records.append(r)
        dump(self.out / "history.json", self.records)
        dump(
            self.out / "status.json",
            {
                "status": "training",
                "latest": r,
                "elapsed_seconds": time.perf_counter() - self.start,
            },
        )
        print(json.dumps(r), flush=True)
        if (epoch + 1) % 5 == 0:
            self.model.save(self.out / "latest.keras")


def run(name):
    out = OUTPUT / "CRISPR-IP" / name
    out.mkdir(exist_ok=True, parents=True)
    if (out / "result.json").exists():
        print(name, "already complete; skip", flush=True)
        return
    if (out / "history.json").exists():
        raise RuntimeError("Incomplete run exists: do not silently restart it.")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(123)
    filename, guide_col = DATASETS[name]
    file = RAW / filename
    f = pd.read_csv(file)
    labels = f.label.to_numpy(dtype=np.int8)
    train, test = train_test_split(
        np.arange(len(f)), test_size=0.2, stratify=labels, random_state=12345
    )
    check_split(name, test, labels)
    x, valid = encode(f, guide_col)
    mapping = np.full(len(f), -1, dtype=np.int64)
    mapping[valid] = np.arange(len(valid))
    tr = train[mapping[train] >= 0]
    te = test[mapping[test] >= 0]
    np.savez_compressed(
        out / "split.npz",
        train=tr,
        test=te,
        original_train=train,
        original_test=test,
        valid_rows=valid,
    )
    manifest = {
        "dataset": name,
        "split_seed": 12345,
        "training_seed": 123,
        "train": len(tr),
        "test": len(te),
        "excluded_train": len(train) - len(tr),
        "excluded_test": len(test) - len(te),
        "threads": 1,
        "batch_size": 4000,
        "max_epochs": 500,
        "early_stop": {
            "monitor": "loss",
            "min_delta": 0.0001,
            "patience": 5,
            "restore_best_weights": False,
        },
        "test_used_during_training": False,
        "tensorflow": tf.__version__,
        "keras": tf.keras.__version__,
        "data_sha256": sha(file),
        "script_sha256": sha(Path(__file__)),
        "official_code_sha256": sha(SOURCE / "codes/CRISPR_IP.py"),
        "compatibility": "NCHW conv replaced by equivalent NHWC conv/permutation for CPU and Keras3; topology unchanged",
        "scope": "separate assay training on our frozen split; one seed; source data retains original duplicates",
    }
    dump(out / "manifest.json", manifest)
    print("TRAIN", name, json.dumps(manifest), flush=True)
    m = model()
    dump(out / "architecture.json", json.loads(m.to_json()))
    y = tf.keras.utils.to_categorical(labels[tr], 2)
    progress = Progress(out)
    early = tf.keras.callbacks.EarlyStopping(
        monitor="loss", min_delta=0.0001, patience=5, restore_best_weights=False
    )
    start = time.perf_counter()
    m.fit(
        dataset(x[mapping[tr]], y, True),
        epochs=500,
        callbacks=[progress, early],
        verbose=0,
    )
    train_seconds = time.perf_counter() - start
    m.save(out / "final.keras")
    p = m.predict(dataset(x[mapping[te]]), verbose=0)[:, 1]
    np.savez_compressed(out / "test_predictions.npz", rows=te, y=labels[te], p=p)
    result = {
        "status": "complete",
        "manifest": manifest,
        "epochs": len(progress.records),
        "training_seconds": train_seconds,
        "metrics": metrics(labels[te], p),
        "checkpoint_sha256": sha(out / "final.keras"),
        "prediction_sha256": sha(out / "test_predictions.npz"),
    }
    dump(out / "result.json", result)
    dump(out / "status.json", {"status": "complete", "epochs": len(progress.records)})
    print("COMPLETE", name, json.dumps(result), flush=True)
    del m, x, f
    gc.collect()
