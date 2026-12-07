#!/usr/bin/env python3
"""复现三个数据集上的最终LightGBM脱靶预测结果。

这是当前项目正式使用的一键入口，包含以下三个任务：

1. DeepCRISPR：312维特征、阳性权重5、653棵树；
2. SITE-seq：222维特征、阳性权重20、701棵树；
3. CIRCLE-seq：229维特征、阳性权重20、1200棵树。

程序固定所有随机种子，并将数值计算和LightGBM都限制为单CPU线程。
每个数据集按照标签进行分层80/20随机拆分，只使用80%训练部分拟合模型，
最后在未参与训练的20%测试部分计算Accuracy、Precision、Recall、F1、
AUROC和AUPRC。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# 必须在导入NumPy、LightGBM等数值库之前设置线程环境变量。
# 这可以避免底层BLAS/OpenMP自动占用多个CPU核心，使电脑风扇负载更低。
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


# 所有数据拆分和LightGBM随机过程使用同一个种子，以保证结果可复现。
SEED = 12345

# DeepCRISPR的序列统一为23位：20 nt protospacer + 3 nt PAM。
DEEP_LENGTH = 23

# DeepCRISPR中使用4种碱基和缺口；未知字符也映射为缺口。
DEEP_BASES = "ATCG-"

# SITE-seq和CIRCLE-seq还可能出现N，因此使用6种字符编码。
EXTERNAL_ALPHABET = "ATCG-N"


# 每个数据集已经在训练集内部完成参数选择。
# 这里保存的是最终锁定配置，正式复现时不再访问测试集调参。
CONFIGS = {
    "deepcrispr": {
        "data_file": "deepcrispr.csv",
        "features": 312,
        "num_boost_round": 653,
        "scale_pos_weight": 5.0,
        "paper": {
            "accuracy": 0.997324,
            "precision": 0.658065,
            "recall": 0.778626,
            "f1": 0.713287,
            "auroc": 0.996556,
            "auprc": 0.782451,
        },
    },
    "site": {
        "data_file": "site_seq.csv",
        "features": 222,
        "num_boost_round": 701,
        "scale_pos_weight": 20.0,
        "paper": {
            "accuracy": 0.986,
            "precision": 0.556,
            "recall": 0.875,
            "f1": 0.680,
            "auroc": 0.991,
            "auprc": 0.850,
        },
    },
    "circle": {
        "data_file": "circle_seq.csv",
        "features": 229,
        "num_boost_round": 1200,
        "scale_pos_weight": 20.0,
        "paper": {
            "accuracy": 0.978,
            "precision": 0.351,
            "recall": 0.870,
            "f1": 0.501,
            "auroc": 0.985,
            "auprc": 0.716,
        },
    },
}


def encode_fixed(series: pd.Series, length: int, alphabet: str) -> np.ndarray:
    """将字符序列转换成固定长度的整数矩阵。

    每一行是一条序列，每一列对应一个碱基位置。`_`统一转换成`-`，
    短序列在右侧补缺口，长序列截断到指定长度。返回矩阵形状为
    ``样本数 × length``。
    """
    values = series.astype(str).str.upper().str.replace("_", "-", regex=False)
    values = values.str.pad(length, side="right", fillchar="-").str[:length]
    raw = np.frombuffer(
        "".join(values).encode("ascii", errors="replace"), dtype=np.uint8
    ).reshape(-1, length)
    default = alphabet.index("N") if "N" in alphabet else alphabet.index("-")
    lookup = np.full(256, default, dtype=np.uint8)
    for index, char in enumerate(alphabet):
        lookup[ord(char)] = index
    return lookup[raw]


def make_crisot_lookup(
    table: pd.DataFrame, alphabet: str, pair_count: int
) -> np.ndarray:
    """把CRISOT参数表转换为可按“碱基对编号、位置”快速查询的矩阵。

    CRISOT仅为前20个protospacer位置提供分数；PAM位置稍后保持为0。
    如果参数表中没有某种碱基组合（例如含N或缺口），对应分数保持为0。
    """
    lookup = np.zeros((pair_count, 20), dtype=np.float32)
    width = len(alphabet)
    for guide_index, guide_base in enumerate(alphabet):
        for off_index, off_base in enumerate(alphabet):
            key = guide_base + off_base
            if key in table.index:
                lookup[guide_index * width + off_index] = table.loc[
                    key, [f"Pos_{position}" for position in range(1, 21)]
                ].to_numpy(np.float32)
    return lookup


def build_deepcrispr_features(
    frame: pd.DataFrame, table: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """构造DeepCRISPR使用的312维显式特征。

    返回值依次为：特征矩阵、二分类标签、特征名称、LightGBM分类特征索引。
    312维由序列位置特征92维、表观遗传特征184维，以及CRISOT和汇总
    特征36维组成。
    """
    # 分别编码guide和候选DNA，再将同一位置的两个碱基组合成一个类别。
    guide = encode_fixed(frame["target_dna"], DEEP_LENGTH, DEEP_BASES)
    off = encode_fixed(frame["off_seq"], DEEP_LENGTH, DEEP_BASES)
    pair = (guide.astype(np.int16) * len(DEEP_BASES) + off).astype(np.int16)

    # 读取target和off-target两侧各4条表观遗传轨道，共8个通道。
    epi_channels = []
    for prefix in ("target_epi", "off_epi"):
        for index in range(1, 5):
            # 原始CSV用A表示该位置存在信号，用N表示不存在信号。
            encoded = encode_fixed(frame[f"{prefix}_{index}"], DEEP_LENGTH, DEEP_BASES)
            epi_channels.append((encoded == 0).astype(np.float32))
    epi = np.stack(epi_channels, axis=-1)

    # mismatch记录每个位置是否不同；crisot记录“碱基组合×位置”经验分数。
    mismatch = (guide != off).astype(np.float32)
    score_lookup = make_crisot_lookup(table, DEEP_BASES, len(DEEP_BASES) ** 2)
    crisot = np.zeros((len(frame), DEEP_LENGTH), dtype=np.float32)
    for position in range(20):
        crisot[:, position] = score_lookup[pair[:, position], position]

    # 六个基础特征块：配对类别、guide、DNA、表观轨道、错配、CRISOT。
    blocks = [
        pair.astype(np.float32),
        guide.astype(np.float32),
        off.astype(np.float32),
        epi.reshape(len(frame), -1),
        mismatch,
        crisot,
    ]
    names = (
        [f"pair_{i}" for i in range(DEEP_LENGTH)]
        + [f"guide_{i}" for i in range(DEEP_LENGTH)]
        + [f"off_{i}" for i in range(DEEP_LENGTH)]
        + [f"epi_{i}_{j}" for i in range(DEEP_LENGTH) for j in range(8)]
        + [f"mismatch_{i}" for i in range(DEEP_LENGTH)]
        + [f"crisot_{i}" for i in range(DEEP_LENGTH)]
    )

    # 将23位划分为5个区域，每个区域计算错配数和CRISOT分数总和。
    summaries: list[np.ndarray] = []
    summary_names: list[str] = []
    for low, high in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 23)):
        summaries.extend(
            [mismatch[:, low:high].sum(1), crisot[:, low:high].sum(1)]
        )
        summary_names.extend(
            [f"mismatch_sum_{low}_{high}", f"crisot_sum_{low}_{high}"]
        )

    # guide_id是官方随机行拆分任务中的分类特征，用于学习guide间基础差异。
    guide_keys = {
        value: index for index, value in enumerate(sorted(frame.target_dna.unique()))
    }
    guide_id = frame.target_dna.map(guide_keys).to_numpy(np.float32)
    summaries.extend([mismatch.sum(1), crisot.sum(1), guide_id])
    summary_names.extend(["mismatch_total", "crisot_total", "guide_id"])
    blocks.append(np.stack(summaries, axis=1).astype(np.float32))
    names += summary_names

    features = np.concatenate(blocks, axis=1)
    # 前69列（pair、guide、off）和最后一列guide_id按分类变量处理。
    categorical = list(range(DEEP_LENGTH * 3)) + [len(names) - 1]
    labels = frame["label"].to_numpy(np.int8)
    return features, labels, names, categorical


def build_external_features(
    frame: pd.DataFrame,
    guide_column: str,
    off_column: str,
    table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """构造SITE-seq或CIRCLE-seq的序列、错配、缺口和CRISOT特征。

    这两个数据集没有DeepCRISPR提供的表观遗传轨道，因此不创建表观特征，
    也不会用0填充虚构的表观信息。SITE-seq最终产生222维特征；包含24位
    对齐和bulge的CIRCLE-seq产生229维特征。
    """
    # 使用数据中实际最长序列决定对齐长度：SITE为23，CIRCLE为24。
    length = max(
        int(frame[guide_column].astype(str).str.len().max()),
        int(frame[off_column].astype(str).str.len().max()),
    )
    guide = encode_fixed(frame[guide_column], length, EXTERNAL_ALPHABET)
    off = encode_fixed(frame[off_column], length, EXTERNAL_ALPHABET)
    width = len(EXTERNAL_ALPHABET)
    pair = guide.astype(np.int16) * width + off
    # 分开记录普通错配、guide侧缺口和off-target侧缺口。
    mismatch = (guide != off).astype(np.float32)
    guide_gap = (guide == EXTERNAL_ALPHABET.index("-")).astype(np.float32)
    off_gap = (off == EXTERNAL_ALPHABET.index("-")).astype(np.float32)

    score_lookup = make_crisot_lookup(table, EXTERNAL_ALPHABET, width**2)
    crisot = np.zeros((len(frame), length), dtype=np.float32)
    for position in range(min(20, length)):
        crisot[:, position] = score_lookup[pair[:, position], position]

    # 外部数据集包含7类逐位置特征，不包含表观遗传通道。
    blocks = [
        pair.astype(np.float32),
        guide.astype(np.float32),
        off.astype(np.float32),
        mismatch,
        guide_gap,
        off_gap,
        crisot,
    ]
    names = (
        [f"pair_{i}" for i in range(length)]
        + [f"guide_{i}" for i in range(length)]
        + [f"off_{i}" for i in range(length)]
        + [f"mismatch_{i}" for i in range(length)]
        + [f"guide_gap_{i}" for i in range(length)]
        + [f"off_gap_{i}" for i in range(length)]
        + [f"crisot_{i}" for i in range(length)]
    )

    # 每5位统计一次错配数、两侧缺口数和CRISOT总分。
    summaries: list[np.ndarray] = []
    summary_names: list[str] = []
    for low in range(0, length, 5):
        high = min(low + 5, length)
        summaries.extend(
            [
                mismatch[:, low:high].sum(1),
                guide_gap[:, low:high].sum(1),
                off_gap[:, low:high].sum(1),
                crisot[:, low:high].sum(1),
            ]
        )
        summary_names.extend(
            [
                f"mismatch_sum_{low}_{high}",
                f"guide_gap_sum_{low}_{high}",
                f"off_gap_sum_{low}_{high}",
                f"crisot_sum_{low}_{high}",
            ]
        )

    # 统计36种对齐碱基组合在整条序列中各出现多少次。
    for pair_code in range(width**2):
        summaries.append((pair == pair_code).sum(1))
        summary_names.append(f"pair_count_{pair_code}")

    # 将完整guide序列映射成一个分类编号。
    guide_keys = {
        value: index
        for index, value in enumerate(sorted(frame[guide_column].astype(str).unique()))
    }
    summaries.extend(
        [
            mismatch.sum(1),
            guide_gap.sum(1),
            off_gap.sum(1),
            crisot.sum(1),
            frame[guide_column].astype(str).map(guide_keys).to_numpy(),
        ]
    )
    summary_names.extend(
        [
            "mismatch_total",
            "guide_gap_total",
            "off_gap_total",
            "crisot_total",
            "guide_id",
        ]
    )
    blocks.append(np.stack(summaries, axis=1).astype(np.float32))
    names += summary_names

    features = np.concatenate(blocks, axis=1)
    categorical = list(range(length * 3)) + [len(names) - 1]
    labels = frame["label"].to_numpy(np.int8)
    return features, labels, names, categorical


def calculate_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    """根据真实标签和预测概率计算论文中使用的全部评价指标。

    Precision、Recall、F1和混淆矩阵使用固定阈值0.5；AUROC和AUPRC使用
    连续预测概率。AUPRC按论文复现代码采用PR曲线梯形积分计算。
    """
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    pr_precision, pr_recall, _ = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(auc(pr_recall, pr_precision)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def lightgbm_parameters(scale_pos_weight: float) -> dict[str, object]:
    """生成三个数据集共用的LightGBM参数。

    ``scale_pos_weight``用于提高少数类阳性样本在损失函数中的权重。
    ``num_threads=1``及固定随机种子用于控制资源并保证确定性。
    """
    return {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.035,
        "num_leaves": 31,
        "max_depth": 8,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.2,
        "lambda_l2": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "verbosity": -1,
        "num_threads": 1,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
    }


def load_dataset(
    name: str, data_directory: Path
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """读取指定数据集并调用相应特征构造函数。

    函数还会检查最终维度，防止输入文件或预处理逻辑变化后静默产生错误结果。
    """
    config = CONFIGS[name]
    frame = pd.read_csv(data_directory / str(config["data_file"]))
    table = pd.read_csv(data_directory / "crisot_score_param.csv", index_col=0)
    if name == "deepcrispr":
        arrays = build_deepcrispr_features(frame, table)
    elif name == "site":
        arrays = build_external_features(frame, "on_seq", "off_seq", table)
    else:
        frame["label"] = frame["label"].astype(np.int8)
        arrays = build_external_features(frame, "sgRNA_seq", "off_seq", table)
    if arrays[0].shape[1] != config["features"]:
        raise RuntimeError(
            f"{name}: expected {config['features']} features, got {arrays[0].shape[1]}"
        )
    return arrays


def train_and_evaluate(name: str, data_directory: Path, output_directory: Path) -> dict:
    """训练一个数据集的最终模型，评价测试集并保存全部复现材料。"""
    # 延迟导入LightGBM，使--check-data在尚未安装macOS libomp时也可以运行。
    import lightgbm as lgb

    config = CONFIGS[name]
    started = time.perf_counter()
    features, labels, feature_names, categorical = load_dataset(name, data_directory)
    # 固定种子进行分层80/20拆分，确保训练集和测试集阳性比例接近。
    indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=SEED
    )

    params = lightgbm_parameters(float(config["scale_pos_weight"]))
    # 只把80%训练样本交给LightGBM；测试样本不会参与拟合。
    training_data = lgb.Dataset(
        features[train_indices],
        label=labels[train_indices],
        feature_name=feature_names,
        categorical_feature=categorical,
    )
    model = lgb.train(
        params,
        training_data,
        num_boost_round=int(config["num_boost_round"]),
        callbacks=[lgb.log_evaluation(0)],
    )
    # 在未参与训练的20%样本上生成概率并计算最终指标。
    probabilities = model.predict(features[test_indices], num_threads=1)
    metrics = calculate_metrics(labels[test_indices], probabilities)

    output_directory.mkdir(parents=True, exist_ok=True)
    model_path = output_directory / f"{name}_lightgbm_model.txt"
    scores_path = output_directory / f"{name}_test_scores.npz"
    result_path = output_directory / f"{name}_metrics.json"
    # 分别保存模型、逐样本概率和人类可读的JSON指标。
    model.save_model(str(model_path))
    np.savez_compressed(
        scores_path,
        indices=test_indices,
        labels=labels[test_indices],
        probabilities=probabilities,
    )
    result = {
        "dataset": name,
        "algorithm": "LightGBM",
        "rows": int(len(labels)),
        "positives": int(labels.sum()),
        "features": int(features.shape[1]),
        "split": "stratified random 80/20",
        "seed": SEED,
        "num_threads": 1,
        "num_boost_round": int(config["num_boost_round"]),
        "scale_pos_weight": float(config["scale_pos_weight"]),
        "test": metrics,
        "paper_crispr_mbtf": config["paper"],
        "reference_source": (
            "author checkpoint, same test records" if name == "deepcrispr"
            else "paper Table 3, original test records unconfirmed"
        ),
        "elapsed_seconds": float(time.perf_counter() - started),
        "model_file": model_path.name,
        "score_file": scores_path.name,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def select_parameters(name: str, data_directory: Path, output_directory: Path) -> None:
    """按原实验的内部开发集方案复算树数与阳性权重，不使用外层测试集评分。"""
    import lightgbm as lgb

    features, labels, names, categorical = load_dataset(name, data_directory)
    indices = np.arange(len(labels))
    train, _ = train_test_split(indices, test_size=0.2, stratify=labels, random_state=SEED)
    fit, dev = train_test_split(
        train, test_size=0.2, stratify=labels[train], random_state=SEED + 1
    )
    training_data = lgb.Dataset(
        features[fit], label=labels[fit], feature_name=names, categorical_feature=categorical
    )
    validation_data = lgb.Dataset(features[dev], label=labels[dev], reference=training_data)
    weights = (20, 5, 10, 30, 50) if name == "deepcrispr" else (20,)
    candidates = []
    for weight in weights:
        model = lgb.train(
            lightgbm_parameters(weight),
            training_data,
            num_boost_round=1200,
            valid_sets=[validation_data],
            callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
        )
        predictions = model.predict(
            features[dev], num_iteration=model.best_iteration, num_threads=1
        )
        metrics = calculate_metrics(labels[dev], predictions)
        candidates.append({
            "scale_pos_weight": weight,
            "num_boost_round": model.best_iteration,
            "development_auprc": metrics["auprc"],
        })
    selected = max(candidates, key=lambda row: row["development_auprc"])
    result = {
        "dataset": name, "split_seed": SEED, "development_split_seed": SEED + 1,
        "fit_rows": len(fit), "development_rows": len(dev),
        "candidates": candidates, "selected": selected,
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    target = output_directory / f"{name}_selection.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Internal development selection: {selected}; saved to {target}", flush=True)


def validate_files(data_directory: Path, selected: list[str] | None = None) -> None:
    """确认本次任务所需的数据集和CRISOT参数表均存在。"""
    required = {"crisot_score_param.csv"}
    names = CONFIGS if selected is None else selected
    required.update(str(CONFIGS[name]["data_file"]) for name in names)
    missing = [name for name in sorted(required) if not (data_directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing input files in " + str(data_directory) + ": " + ", ".join(missing)
        )


def main() -> None:
    """解析命令行参数，并按顺序运行一个或全部数据集。"""
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run the fixed LightGBM benchmarks on DeepCRISPR, SITE-seq and CIRCLE-seq."
    )
    parser.add_argument(
        "--dataset",
        choices=("all", "deepcrispr", "site", "circle"),
        default="all",
        help="Dataset to run; default: all.",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=repo_root / "data" / "raw"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=repo_root / "outputs" / "model"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-data",
        action="store_true",
        help="Check that the requested input files exist; use data/prepare.py --check for hashes.",
    )
    mode.add_argument(
        "--select-parameters", action="store_true",
        help="Recompute the paper's internal development selection instead of fitting final models.",
    )
    args = parser.parse_args()
    selected = list(CONFIGS) if args.dataset == "all" else [args.dataset]
    validate_files(args.data_dir, selected)
    if args.check_data:
        print(f"Input files are complete: {args.data_dir}")
        return

    # all模式严格顺序执行三个任务，不会并行占用多个CPU核心。
    if args.select_parameters:
        for name in selected:
            select_parameters(name, args.data_dir, args.output_dir)
        return
    all_results = [
        train_and_evaluate(name, args.data_dir, args.output_dir) for name in selected
    ]
    if len(all_results) > 1:
        summary_path = args.output_dir / "all_metrics.json"
        summary_path.write_text(
            json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Combined results: {summary_path}")


if __name__ == "__main__":
    main()
