"""R-CRISPR：复用CRISPR-M公开比较实现，明确不标作作者官方代码复现。"""

import train_net as runner
import ast, argparse

tf = runner.tf
repo = runner.common.ASSETS / "CRISPR-M"
source = repo / "test/1indel/R-CRISPR/R-CRISPR.py"
encoding = repo / "codes/encoding.py"
runner.MODEL_NAME = "R-CRISPR"
runner.EXTRA_MANIFEST = dict(
    source=str(source.relative_to(runner.common.ROOT)),
    source_sha256=runner.common.sha(source),
    encoder_sha256=runner.common.sha(encoding),
    adapter_sha256=runner.common.sha(runner.Path(__file__)),
    implementation_origin="CRISPR-M公开基线实现，非已核验的R-CRISPR作者仓库",
    compatibility="tf.nn.relu替换为等价Keras ReLU，避免Keras3符号张量错误",
)
tree = ast.parse(encoding.read_text())
scope = {"np": runner.np}
exec(
    compile(
        ast.Module(
            body=[
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef)
                and n.name == "encode_by_r_crispr_method"
            ],
            type_ignores=[],
        ),
        str(encoding),
        "exec",
    ),
    scope,
)
runner.ENCODE_PAIR = scope["encode_by_r_crispr_method"]


class CompatibleRelu(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Attribute)
            and ast.unparse(node.func) == "tf.nn.relu"
        ):
            node.func = ast.parse("tf.keras.layers.ReLU()", mode="eval").body
        return node


def build():
    tree = ast.parse(source.read_text())
    body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("ConvBn", "RepVGGBlock", "R_CRISPR_model")
    ]
    tree = ast.fix_missing_locations(
        CompatibleRelu().visit(ast.Module(body=body, type_ignores=[]))
    )
    scope = {
        "tf": tf,
        "keras": tf.keras,
        "layers": tf.keras.layers,
        "Model": tf.keras.Model,
    }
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
    exec(compile(tree, str(source), "exec"), scope)
    m = scope["R_CRISPR_model"]()
    m.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="binary_crossentropy",
    )
    return m


runner.build = build
