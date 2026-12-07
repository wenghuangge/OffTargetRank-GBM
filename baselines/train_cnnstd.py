"""CNN_std Keras基线，复用CRISPR-M副本；仅在支持的无缺口23nt子集训练/测试。"""

import train_net as runner
import argparse, ast

tf, np = runner.tf, runner.np
root = runner.common.ASSETS / "CRISPR-M/test/3mismatch/CNN_std"
source = root / "cnn_std_keras.py"
encoder = root / "load_4_cnn_std.py"
runner.MODEL_NAME = "CNN_std"
runner.BATCH_SIZE = 100
runner.MAX_EPOCHS = 200
runner.OUTPUT_DIM = 2
runner.EXTRA_MANIFEST = dict(
    source=str(source.relative_to(runner.common.ROOT)),
    source_sha256=runner.common.sha(source),
    encoder_sha256=runner.common.sha(encoder),
    adapter_sha256=runner.common.sha(runner.Path(__file__)),
    implementation_origin="CRISPR-M仓库中的CNN_std Keras副本，非TF权重版本",
    scope="同一外部分割的23nt无缺口支持子集；不代表完整CIRCLE测试",
    protocol_change="完整支持训练子集单次训练，训练损失早停，最多200轮",
)


def build():
    L = tf.keras.layers
    inp = L.Input((1, 23, 4))
    branches = [
        L.Conv2D(10, (1, k), padding="same", activation="relu")(inp)
        for k in (1, 2, 3, 5)
    ]
    x = L.BatchNormalization()(L.Concatenate()(branches))
    x = L.MaxPool2D(pool_size=(1, 5))(x)
    x = L.Flatten()(x)
    x = L.Dense(100, activation="relu")(x)
    x = L.Dense(23, activation="relu")(x)
    out = L.Dense(2, activation="softmax")(L.Dropout(0.15)(x))
    m = tf.keras.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="binary_crossentropy",
    )
    return m


def encode(frame, col):
    tree = ast.parse(encoder.read_text())
    scope = {"np": np}
    exec(
        compile(
            ast.Module(
                body=[
                    n
                    for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "encode"
                ],
                type_ignores=[],
            ),
            str(encoder),
            "exec",
        ),
        scope,
    )
    valid = []
    pairs = []
    for i, (a, b) in enumerate(zip(frame[col].astype(str), frame.off_seq.astype(str))):
        a, b = a.upper(), b.upper()
        # 24位中双方共有的前导补齐可移除；单侧缺口不能丢弃或压缩。
        if len(a) == len(b) == 24 and a[0] in "_-" and b[0] in "_-":
            a, b = a[1:], b[1:]
        if len(a) != 23 or len(b) != 23:
            continue
        a = "".join(y if x == "N" else x for x, y in zip(a, b))
        if set(a + b) - set("ATGC"):
            continue
        valid.append(i)
        pairs.append((a, b))
    alphabet = "ATGC"
    idx = {c: i for i, c in enumerate(alphabet)}
    raw = np.array(
        [[[idx[c] for c in a], [idx[c] for c in b]] for a, b in pairs], np.int8
    )
    eye = np.eye(4, dtype=np.int8)
    x = np.bitwise_or(eye[raw[:, 0]], eye[raw[:, 1]])[:, None].astype(np.float32)
    for j in np.unique(np.linspace(0, len(pairs) - 1, 50, dtype=int)):
        np.testing.assert_array_equal(x[j], scope["encode"](*pairs[j]))
    return x, np.array(valid, dtype=np.int64)


runner.build = build
runner.encode = encode
