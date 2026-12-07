def fit_glove(x, out):
    """Estimate 16 pair-token embeddings using only the frozen training rows."""
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    counts = np.zeros((16, 16), dtype=np.float32)
    for offset in range(1, 6):
        keys = x[:, :-offset] * 16 + x[:, offset:]
        matrix = np.bincount(keys.ravel(), minlength=256).reshape(16, 16)
        counts += matrix + matrix.T
    rng = np.random.default_rng(123)
    left, right = rng.normal(0, 0.02, (2, 16, 100)).astype(np.float32)
    bias_left = np.zeros(16, dtype=np.float32)
    bias_right = bias_left.copy()
    weight = np.minimum(counts / 100, 1) ** 0.75
    target = np.log(np.maximum(counts, 1))
    params = [left, right, bias_left, bias_right]
    accum = [np.ones_like(p) for p in params]
    for _ in range(10_000):
        error = weight * (left @ right.T + bias_left[:, None] + bias_right - target)
        gradients = (error @ right, error.T @ left, error.sum(1), error.sum(0))
        for param, acc, grad in zip(params, accum, gradients):
            acc += grad**2
            param -= 0.05 * grad / np.sqrt(acc)
    np.savetxt(
        out / "glove_train_only.csv",
        np.column_stack([np.arange(16), left + right]),
        delimiter=",",
    )
