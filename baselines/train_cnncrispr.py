"""Fit CnnCrispr with the authors' GloVe embeddings on compatible records in the fixed split."""

import train_net as runner
import argparse, ast

tf, np = runner.tf, runner.np
root = runner.common.ASSETS / "CnnCrispr"
source = root / "CnnCrispr_code/model_get.py"
embedding = root / "CnnCrispr_final/Encoded_data/Class/keras_GloVeVec_5_100_10000.csv"
runner.MODEL_NAME = "CnnCrispr"
runner.BATCH_SIZE = 512
runner.MAX_EPOCHS = 20
runner.OUTPUT_DIM = 2
runner.EXTRA_MANIFEST = dict(
    source=str(source.relative_to(runner.common.ROOT)),
    source_sha256=runner.common.sha(source),
    adapter_sha256=runner.common.sha(runner.Path(__file__)),
    encoder_sha256=runner.common.sha(root / "CnnCrispr_code/data_preprocess.py"),
    learning_rate=0.01,
    scope=(
        "Gap-free 23-nt records from the fixed outer split, initialized with the released "
        "GloVe embeddings. The original paper used a different test protocol."
    ),
    implementation_origin=(
        "The authors' model1 classifier with the Model_twoset optimizer and balanced "
        "sampler, initialized with their released GloVe embeddings."
    ),
    protocol_change=(
        "One fit with early stopping on training loss, for up to 20 epochs. The test "
        "set is held out from validation and learning-rate selection."
    ),
    sampling=(
        "Each batch uses 256 shuffled negatives and 256 positives sampled with "
        "replacement. Negatives are reshuffled each epoch. The sampler drops the "
        "last batch if fewer than 256 negatives remain."
    ),
    embedding_provenance=(
        "The authors trained the 16 base-pair embeddings on DeepCRISPR without "
        "labels. This run reuses their embeddings without pretraining on the "
        "SITE-seq or CIRCLE-seq test sets."
    ),
)


def build():
    raw = runner.pd.read_csv(embedding, header=None).to_numpy()
    weights = np.zeros((16, 100), np.float32)
    for row in raw:
        weights[int(row[0])] = row[1:]
    tree = ast.parse(source.read_text())
    scope = {}
    for name in (
        "Bidirectional",
        "LSTM",
        "BatchNormalization",
        "Dense",
        "Activation",
        "Dropout",
        "Flatten",
        "Conv1D",
    ):
        scope[name] = getattr(tf.keras.layers, name)
    exec(
        compile(
            ast.Module(
                body=[
                    n
                    for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "model1"
                ],
                type_ignores=[],
            ),
            str(source),
            "exec",
        ),
        scope,
    )
    m = tf.keras.Sequential(
        [
            tf.keras.layers.Input((23,), dtype="int32"),
            tf.keras.layers.Embedding(16, 100, weights=[weights], trainable=True),
        ]
    )
    m, _ = scope["model1"](m)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy",
    )
    return m


def encode(frame, col):
    valid = []
    pairs = []
    idx = {c: i for i, c in enumerate("ACGT")}
    for i, (a, b) in enumerate(zip(frame[col].astype(str), frame.off_seq.astype(str))):
        a, b = a.upper(), b.upper()
        if len(a) == len(b) == 24 and a[0] in "_-" and b[0] in "_-":
            a, b = a[1:], b[1:]
        if len(a) != 23 or len(b) != 23:
            continue
        # Replace an unspecified guide base (N in the PAM) with the aligned candidate base.
        a = "".join(y if x == "N" else x for x, y in zip(a, b))
        if set(a + b) - set(idx):
            continue
        valid.append(i)
        pairs.append((a, b))
    x = np.array(
        [[4 * idx[a] + idx[b] for a, b in zip(g, o)] for g, o in pairs], np.int32
    )
    assert x.shape == (len(valid), 23) and x.min() >= 0 and x.max() < 16
    return x, np.array(valid, dtype=np.int64)


original_ds = runner.ds


def ds(x, y=None, training=False):
    if not training:
        return original_ds(x, y, False)
    negative = np.flatnonzero(y[:, 1] == 0)
    positive = np.flatnonzero(y[:, 1] == 1)
    steps = len(negative) // 256
    rng = np.random.default_rng(123)
    if not steps or not len(positive):
        raise ValueError(
            "Balanced sampling requires at least 256 negative records and one positive record."
        )

    def batches():
        order = rng.permutation(negative)
        for i in range(steps):
            rows = np.empty(512, np.int64)
            rows[::2] = order[i * 256 : (i + 1) * 256]
            rows[1::2] = rng.choice(positive, 256, replace=True)
            yield x[rows], y[rows].astype(np.float32)

    data = tf.data.Dataset.from_generator(
        batches,
        output_signature=(
            tf.TensorSpec((512, 23), tf.int32),
            tf.TensorSpec((512, 2), tf.float32),
        ),
    )
    data = data.apply(tf.data.experimental.assert_cardinality(steps))
    opt = tf.data.Options()
    opt.threading.private_threadpool_size = 1
    opt.threading.max_intra_op_parallelism = 1
    return data.with_options(opt)


runner.build = build
runner.encode = encode
runner.ds = ds
