# OffTargetRank-GBM

OffTargetRank-GBM 用于对 CRISPR-Cas9 脱靶候选位点进行排序。本仓库收录论文《基于梯度提升树的 CRISPR-Cas9 脱靶位点排序：区域及全序列特征的跨导向序列与跨实验来源评估》的实现与实验结果。主模型将逐位置配对、区域与全序列统计输入 LightGBM，在数据提供时纳入 CRISOT 位置评分及表观遗传轨道。

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 复现三个数据集的主模型 | [训练与测试入口](model/run_benchmark.py)，按下文命令运行 |
| 准备数据、核对版本 | [数据来源与校验](data/README.md) |
| 重算 CRISPR-MBTF 的 DeepCRISPR 指标，或重训对照模型 | [基线说明](baselines/README.md) |
| 运行消融、未见导向序列、跨来源及重复输入对照 | [补充实验说明](experiments/README.md) |
| 查看主表、评估范围及论文图表 | [归档结果与图表](results/README.md) |

只阅读论文结果时，可在仓库根目录执行 `python3 results/render.py --tables-only`。此命令只需 Python 标准库，从归档数值生成表 4–12、S1、S4–S6，写入 `outputs/paper/tables.md`。表 8 与 S4 使用三种子树模型汇总，表 9 使用固定配置的预测。

## 运行主模型

在仓库根目录执行以下命令。推荐 Python 3.12，macOS 上的 LightGBM 需要 OpenMP 运行库，可通过 Homebrew 安装 `libomp`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data/prepare.py --download
python model/run_benchmark.py --dataset deepcrispr
```

如本地已有数据，可用 `python data/prepare.py --check` 校验已准备的文件。主模型按单个 CPU 线程训练。将数据集参数改为 `site` 或 `circle` 可单独运行对应任务，`all` 按顺序运行三项。输出保存于 `outputs/model/`，包括指标 JSON、LightGBM 模型以及包含测试行索引、标签、预测分数的 NPZ 文件。

| 固定随机划分 | 特征数 | 阳性权重 | 树数 | 测试记录 | AUPRC | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepCRISPR | 312 | 5 | 653 | 30,647 | 0.8285 | 0.7570 |
| SITE-seq | 222 | 20 | 701 | 43,547 | 0.8796 | 0.7481 |
| CIRCLE-seq | 229 | 20 | 1,200 | 116,990 | 0.7592 | 0.6070 |

三个数据集各自按标签分层留出 20% 测试记录，划分种子为 12345。AUPRC 使用梯形积分，F1 使用固定阈值 0.5。主入口直接使用论文选定的配置。若要核对参数选择过程，可执行下列命令。

```bash
python model/run_benchmark.py --dataset deepcrispr --select-parameters
```

该命令在外层训练集内另取 20% 为开发集（种子 12346），以开发集 AP 早停，并记录最佳轮数。DeepCRISPR 比较阳性权重 5、10、20、30、50，按开发集梯形 AUPRC 选取权重。SITE-seq 与 CIRCLE-seq 的阳性权重固定为 20。开发集选择记录写入 `outputs/model/*_selection.json`。

## 如何解读对照结果

DeepCRISPR 的 CRISPR-MBTF 指标来自作者权重在同一测试集上的复评。SITE-seq 与 CIRCLE-seq 的 CRISPR-MBTF 指标引自原论文表 3，属于文献参考。CIRCLE-seq 中支持全部测试记录的模型与仅支持 23 位无缺口输入的模型分表比较。逐项结果保留了指标来源与测试范围。[主表数据](results/data/random_split.csv) · [CRISPR-MBTF 原论文](https://doi.org/10.1093/bib/bbag216)

## 仓库与本地文件

源代码、输入文件清单及论文的轻量结果位于 Git 工作区。原始数据位于 `data/raw/`，公开权重和可选外部数据位于 `data/external/`，训练及绘图产物写入 `outputs/`。这些本地文件由 `.gitignore` 管理。基线的额外依赖和上游来源列在各模块说明中。
