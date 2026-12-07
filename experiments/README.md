# 消融与补充验证

本目录复用 [主模型的特征构建与固定参数](../model/run_benchmark.py)。所有命令从仓库根目录运行，先按根目录说明准备输入并安装依赖。LightGBM 和数值库默认使用单 CPU 线程。

## 运行方式

每次运行指定一个数据集和一个特征配置。省略 `--variant` 会列出该任务支持的配置。指定配置但不加 `--run` 只检查划分并显示各折样本数。加 `--run` 后开始训练。完整配置结果放在 `outputs/experiments/<任务>/<数据集>/<配置>/<训练种子>/`，包含输入文件 SHA-256、每折训练／测试行号、标签、预测和汇总指标。已有完整输出时会提示使用新的 `--output-dir`。

| 命令中的任务 | 数据集 | 对应论文实验 | 配置示例 |
|---|---|---|---|
| `ablation` | `deepcrispr` | 表 7，固定随机测试集，默认种子 12345。论文对三个训练种子取均值 | `full`、`no_summary`、`no_epi`、`no_crisot`、`no_guide_id`，另有三种 `epi_*` 压缩表示 |
| `ablation` | `site`、`circle` | 表 8，随机划分四组消融，均保留 36 项配对组成计数 | `no_summary`、`global_only`、`regional_only`、`full` |
| `unseen` | `site`、`circle` | 补充表 S4，按导向序列分层分组五折，固定树数 | `position`、`global`、`regional`、`CRISPR-Net` |
| `transfer` | `site` | 补充表 S4，SITE-seq 训练、GUIDE-seq 测试 | 同 `unseen` |
| `overlap` | `circle` | 补充表 S5，固定测试记录，比较三个训练集 | `original`、`purge_exact`、`matched_removal` |
| `support` | `site` | 补充表 S5，仅使用前 20 位汉明距离 ≤6 的训练与测试记录 | `with_sums`、`without_sums` |
| `coordinates` | `circle` | 补充表 S5，保留 CRISOT，按 sgRNA 碱基序号查分，在该坐标规则下比较汇总特征 | `with_sums`、`without_sums` |

### 随机划分

每个配置使用主实验的树数、阳性权重和分层 80%／20% 划分。默认按发布代码重新拟合完整模型。以下示例生成 SITE-seq 上“全序列求和”与“无求和”的配对结果。

```bash
python experiments/run.py ablation --dataset site --variant global_only --run
python experiments/run.py ablation --dataset site --variant no_summary --run
python experiments/compare.py ablation --dataset site --left global_only --right no_summary
```

DeepCRISPR 三种子消融与 CIRCLE-seq 重复输入对照需先分别以 `--seed 12345`、`--seed 23456`、`--seed 34567` 运行每个配置，再调用比较脚本。随机划分的 AUPRC 在原始测试记录上按梯形积分计算。三种子比较先对每条导向序列的 AP 在种子间取均值，再按导向序列配对重采样。

### 未见导向序列和跨来源

```bash
python experiments/run.py unseen --dataset circle --variant regional
python experiments/run.py unseen --dataset circle --variant regional --run
python data/prepare.py --download --with-guide-seq
python experiments/run.py transfer --dataset site --variant position --run
```

`transfer` 的训练集来自 SITE-seq，外部测试文件默认为 `data/external/GUIDEseq_test.csv`（可用 `--external` 指定）。外部导向序列须与三个主数据集互斥，故也要准备 DeepCRISPR 与 CIRCLE-seq 主数据。源文件来自 [CrisprPr 的固定仓库版本](https://github.com/mochew/CrisprPr/blob/d207ce0b5e5f7c1d9ba47d5d0f19edc8f2beafc2/data/test_data/GUIDEseq_test.csv)。

这两类任务去除 CRISOT 与导向序列标识。`global` 在位置特征上同时增加配对组成计数和全序列求和，`regional` 进一步增加区域求和。对同一生物学序列对的多种对齐取预测均值，正例数为零的导向序列不参与宏平均。跨来源测试经筛选后训练序列对为 187,330，测试序列对为 1,163,904；57 条测试导向序列中，44 条参与宏 AP 和 Recall@K 计算。

SITE-seq 的 9 条导向序列和 CIRCLE-seq 的 10 条导向序列沿用论文实验存档中的五折分配。[`guide_folds.json`](guide_folds.json) 按数据集及第 0 至 4 折列出该折的测试与内部开发导向序列，以去除对齐缺口和 PAM 后的导向序列的 SHA-256 值标识。LightGBM 与 CRISPR-Net 在各自环境中读取同一份分配。内部开发导向序列仅用于需要选树数的 `support` 与 `coordinates` 实验。

在同一随机种子下，scikit-learn 1.8.0 原生分组器重新生成的测试折在两个数据集上均为 0/5 折与原折编号完全一致。读取固定分配后，1.6.1 和 1.8.0 中两个数据集的全部 10 折训练与测试行索引均与原存档逐行一致，`support` 与 `coordinates` 的内部拟合和开发集也已核对。

如需训练 CRISPR-Net，按 [基线说明](../baselines/README.md) 单独准备 TensorFlow 环境与作者编码、架构源文件，再将配置指定为 `--variant CRISPR-Net`。该网络训练种子为 123，最多 100 轮，以训练损失早停。

### 受控诊断

`overlap` 在三个训练种子下固定 CIRCLE-seq 原始随机测试集。定向删减剔除训练集中和测试对齐输入相同的 811 条记录；匹配对照按导向序列和标签各层随机删除等量记录。评估单位为原始测试记录。

`support` 和 `coordinates` 使用导向序列分组五折。每折训练集合内部留出一部分导向序列，以宏 AP 选树数，再对外层训练数据拟合。两个配置均保留 36 项配对组成计数。SITE-seq 的范围对照移除 CRISOT，CIRCLE-seq 的坐标对照保留 CRISOT。坐标对照按唯一生物学序列对汇总。

```bash
python experiments/run.py support --dataset site --variant with_sums --run
python experiments/run.py support --dataset site --variant without_sums --run
python experiments/compare.py support --dataset site --left with_sums --right without_sums
```

`compare.py` 的差值方向为左侧配置减右侧配置，给出固定预测上的导向序列配对自举 95% 区间。置信区间针对宏指标；多种子整体 AUPRC 另报均值和样本标准差。更多原始训练记录保存在作者本地实验档案中。
