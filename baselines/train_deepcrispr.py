"""Supervised training of the released DeepCRISPR off-target topology.

The public release exposes its classifier graph and final weights. This run
initializes the graph from scratch to keep the frozen test labels out of training.
"""

import train_net as runner

tf, np = runner.tf, runner.np
source = runner.common.ASSETS / "DeepCRISPR/deepcrispr/deepcrispr_src.py"
encoder = runner.common.ASSETS / "DeepCRISPR/deepcrispr/utils.py"
runner.MODEL_NAME = "DeepCRISPR"
runner.BATCH_SIZE = 256
runner.MAX_EPOCHS = 50
runner.OUTPUT_DIM = 2
runner.EXTRA_MANIFEST = {
    "source": str(source.relative_to(runner.common.ROOT)),
    "source_sha256": runner.common.sha(source),
    "encoder_sha256": runner.common.sha(encoder),
    "adapter_sha256": runner.common.sha(runner.Path(__file__)),
    "implementation_origin": "Keras port of released build_offtar_model, random initialization",
    "scope": "supervised DeepCRISPR architecture; original semi-supervised pretraining omitted",
    "learning_rate": 0.001,
    "sampling": "128 negatives and 128 positives per batch, positives sampled with replacement",
    "protocol_change": "50-epoch cap, one training pass with training-loss early stopping, no upstream checkpoint",
}


def build():
    layers = tf.keras.layers
    pair = layers.Input((2, 23, 8))
    towers = []
    for member in range(2):
        x = pair[:, member : member + 1]
        for width, step in zip((32, 64, 64, 256, 256), (1, 2, 1, 2, 1)):
            x = layers.Conv2D(width, (1, 3), strides=(step, step), padding="same")(x)
            x = layers.BatchNormalization(momentum=0, scale=False)(x)
            x = layers.ReLU()(x)
        towers.append(x)
    x = layers.Concatenate()(towers)
    for width, step, padding in (
        (512, 2, "same"),
        (512, 1, "same"),
        (1024, 1, "valid"),
    ):
        x = layers.Conv2D(width, (1, 3), strides=(step, step), padding=padding)(x)
        x = layers.BatchNormalization(momentum=0.99)(x)
        x = layers.ReLU()(x)
    predictions = layers.Flatten()(layers.Conv2D(2, 1, activation="softmax")(x))
    model = tf.keras.Model(pair, predictions)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001), loss="categorical_crossentropy"
    )
    return model


def encode(frame, col):
    eye = np.zeros((256, 4), dtype=np.float32)
    eye[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.eye(4, dtype=np.float32)

    def chars(name, pattern):
        values = frame[name]
        assert values.str.fullmatch(pattern).all(), name
        return np.frombuffer("".join(values).encode(), dtype=np.uint8).reshape(-1, 23)

    members = []
    for sequence, prefix in ((col, "target"), ("off_seq", "off")):
        bases = eye[chars(sequence, "[ATGC]{23}")]
        epi = np.stack(
            [chars(f"{prefix}_epi_{i}", "[AN]{23}") == ord("A") for i in range(1, 5)],
            axis=-1,
        ).astype(np.float32)
        members.append(np.concatenate((bases, epi), axis=-1))
    return np.stack(members, axis=1), np.arange(len(frame))


original_dataset = runner.ds


def dataset(x, y=None, training=False):
    if not training:
        return original_dataset(x, y, training)
    negative = np.flatnonzero(y[:, 0])
    positive = np.flatnonzero(y[:, 1])
    half = runner.BATCH_SIZE // 2
    rng = np.random.default_rng(123)
    steps = int(np.ceil(len(negative) / half))

    def batches():
        for chunk in np.array_split(rng.permutation(negative), steps):
            rows = np.concatenate(
                (chunk, rng.choice(positive, len(chunk), replace=True))
            )
            yield x[rows], y[rows].astype(np.float32)

    ds = tf.data.Dataset.from_generator(
        batches,
        output_signature=(
            tf.TensorSpec((None, 2, 23, 8), tf.float32),
            tf.TensorSpec((None, 2), tf.float32),
        ),
    )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return ds.apply(tf.data.experimental.assert_cardinality(steps)).with_options(
        options
    )


runner.build = build
runner.encode = encode
runner.ds = dataset
