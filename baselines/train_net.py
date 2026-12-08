#!/usr/bin/env python3
"""Fit CRISPR-Net once on the fixed split using one thread, one seed and training-loss early stopping."""
import ast, importlib.util, json, time
from pathlib import Path
import train_ip as common

np, pd, tf = common.np, common.pd, common.tf
SOURCE = common.ASSETS / "CRISPR-Net/code"
MODEL_NAME = "CRISPR-Net"
EXTRA_MANIFEST = {}
ENCODE_PAIR = None
PREPARE = None
BATCH_SIZE = 10000
MAX_EPOCHS = 100
OUTPUT_DIM = 1


def build():
    # Load just the model functions so the upstream training and evaluation code does not run.
    source = SOURCE / "evaluate_CRISPR_Net.py"
    tree = ast.parse(source.read_text())
    body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("conv2d_bn", "CRISPR_Net_model")
    ]
    scope = {"keras": tf.keras, "layers": tf.keras.layers, "Model": tf.keras.Model}
    for name in (
        "Input",
        "Dense",
        "Reshape",
        "Conv2D",
        "Flatten",
        "LSTM",
        "BatchNormalization",
        "Bidirectional",
        "GRU",
    ):
        scope[name] = getattr(tf.keras.layers, name)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), scope)
    m = scope["CRISPR_Net_model"]()
    m.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="binary_crossentropy",
    )
    return m


def encode(frame, col):
    encode_pair = ENCODE_PAIR
    if encode_pair is None:
        spec = importlib.util.spec_from_file_location(
            "net_encoder", SOURCE / "Encoder_sgRNA_off.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def encode_pair(a, b):
            return module.Encoder(a, b).on_off_code

    # The upstream encoder uses '_' for alignment gaps and '-' for padding.
    alphabet = "ATGC_-"
    lookup = {c: i for i, c in enumerate(alphabet)}
    lut = np.empty((6, 6, 7), np.float32)
    for i, a in enumerate(alphabet):
        for j, b in enumerate(alphabet):
            lut[i, j] = encode_pair(a * 24, b * 24)[0]
    pairs = []
    valid = []
    for i, (a, b) in enumerate(zip(frame[col].astype(str), frame.off_seq.astype(str))):
        a, b = a.upper(), b.upper()
        if max(len(a), len(b)) > 24:
            continue
        a, b = a.rjust(24, "-"), b.rjust(24, "-")
        a = "".join(y if x == "N" else x for x, y in zip(a, b))
        if set(a + b) - set(alphabet):
            continue
        pairs.append((a, b))
        valid.append(i)
    raw = np.array(
        [[[lookup[c] for c in a], [lookup[c] for c in b]] for a, b in pairs], np.int8
    )
    x = lut[raw[:, 0], raw[:, 1]][:, None]
    for j in np.unique(np.linspace(0, len(pairs) - 1, 50, dtype=int)):
        np.testing.assert_array_equal(x[j, 0], encode_pair(*pairs[j]))
    return x, np.array(valid, dtype=np.int64)


def ds(x, y=None, training=False):
    d = tf.data.Dataset.from_tensor_slices(x if y is None else (x, y))
    if training:
        d = d.shuffle(len(x), seed=123, reshuffle_each_iteration=True)
    opt = tf.data.Options()
    opt.threading.private_threadpool_size = 1
    opt.threading.max_intra_op_parallelism = 1
    return d.batch(BATCH_SIZE).with_options(opt)


def run(name, check_only=False):
    out = common.OUTPUT / MODEL_NAME / name
    if (out / "result.json").exists():
        return
    if (out / "history.json").exists() or (out / "selection/history.json").exists():
        raise RuntimeError("Found an incomplete training run. Refusing to restart it automatically.")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(123)
    filename, guide_col = common.DATASETS[name]
    file = common.RAW / filename
    frame = pd.read_csv(file)
    labels = frame.label.to_numpy(dtype=np.int8)
    train, test = common.train_test_split(
        np.arange(len(frame)), test_size=0.2, stratify=labels, random_state=12345
    )
    common.check_split(name, test, labels)
    x, valid = encode(frame, guide_col)
    mapping = np.full(len(frame), -1, np.int64)
    mapping[valid] = np.arange(len(valid))
    tr = train[mapping[train] >= 0]
    te = test[mapping[test] >= 0]
    manifest = dict(
        dataset=name,
        model="CRISPR-Net",
        train=len(tr),
        test=len(te),
        excluded_train=len(train) - len(tr),
        excluded_test=len(test) - len(te),
        split_seed=12345,
        training_seed=123,
        threads=1,
        batch_size=10000,
        epochs=100,
        learning_rate=0.0001,
        test_used_during_training=False,
        script_sha256=common.sha(Path(__file__)),
        data_sha256=common.sha(file),
        tensorflow=tf.__version__,
        scope=(
            "Authors' architecture and hyperparameters, evaluated on this benchmark's "
            "fixed random split for each dataset."
        ),
    )
    # Fit once on all compatible training rows and use their loss for early stopping.
    manifest.update(
        fit_train=len(tr),
        validation=0,
        early_stop=dict(
            monitor="loss", min_delta=0.0001, patience=10, restore_best_weights=True
        ),
        protocol="one fit on supported outer training rows; training-loss early stopping",
        model=MODEL_NAME,
    )
    manifest.update(EXTRA_MANIFEST)
    manifest.update(batch_size=BATCH_SIZE, epochs=MAX_EPOCHS)
    assert not np.intersect1d(tr, te).size
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    if PREPARE is not None:
        out.mkdir(parents=True, exist_ok=True)
        PREPARE(x[mapping[tr]], out)
    m = build()
    assert m(x[:2], training=False).shape == (2, OUTPUT_DIM)
    if check_only:
        return
    out.mkdir(parents=True, exist_ok=True)
    common.dump(out / "manifest.json", manifest)
    common.dump(out / "architecture.json", json.loads(m.to_json()))
    np.savez_compressed(out / "split.npz", train=tr, test=te, valid_rows=valid)
    progress = common.Progress(out)
    start = time.perf_counter()
    early = tf.keras.callbacks.EarlyStopping(
        monitor="loss", min_delta=0.0001, patience=10, restore_best_weights=True
    )
    target = (
        labels[tr].astype(np.float32)
        if OUTPUT_DIM == 1
        else tf.keras.utils.to_categorical(labels[tr], OUTPUT_DIM)
    )
    m.fit(
        ds(x[mapping[tr]], target, True),
        epochs=MAX_EPOCHS,
        callbacks=[progress, early],
        verbose=0,
    )
    elapsed = time.perf_counter() - start
    m.save(out / "final.keras")
    pred = m.predict(ds(x[mapping[te]]), verbose=0)
    p = pred.ravel() if OUTPUT_DIM == 1 else pred[:, 1]
    np.savez_compressed(out / "test_predictions.npz", rows=te, y=labels[te], p=p)
    result = dict(
        status="complete",
        manifest=manifest,
        training_seconds=elapsed,
        epochs=len(progress.records),
        metrics=common.metrics(labels[te], p),
        prediction_sha256=common.sha(out / "test_predictions.npz"),
    )
    common.dump(out / "result.json", result)
    common.dump(out / "status.json", {"status": "complete"})
    print("COMPLETE", name, json.dumps(result), flush=True)
