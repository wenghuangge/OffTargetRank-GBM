# 论文结果与图表

从仓库根目录运行下列命令，可以用归档统计量生成定稿中的表 4–12、补充表 S1/S4/S5/S6、图 2 和图 3。脚本输出至 `outputs/paper/`。主表按未舍入的指标确定最高值，同一批测试记录才参与比较。图和表使用已完成的实验结果，无需训练模型。

```bash
python results/render.py --tables-only
python -m pip install "matplotlib>=3.6"
python results/render.py
```

`--out-dir` 可指定其他输出目录。表格仅需 Python 标准库，图 2 和图 3 同时生成 PNG 与 PDF。图 1 的原始可编辑图见 [模型架构图](figure1_architecture.drawio)，可用 diagrams.net 打开并导出。

| 文件 | 对应结果 | 数据范围与计算方法 |
| --- | --- | --- |
| [random_split.csv](data/random_split.csv) | 表 4–6、S1 | 记录级分层随机测试。完整测试记录分数按来源区分本文模型、同划分重训和官方权重复评，另列两条已发表的参考值。S1 包含 66,376 条 CIRCLE-seq 无缺口兼容记录。 |
| [random_split_paired.json](data/random_split_paired.json) | 表 5–6 对应的正文比较 | SITE-seq 上 LightGBM 对 R-CRISPR，CIRCLE-seq 上 LightGBM 对 CRISPR-IP。记录测试集整体梯形 AUPRC 的差值、配对区间、样本数和行号／标签校验值。 |
| [figure2_pr.csv.gz](data/figure2_pr.csv.gz) | 图 2 | 从 SITE-seq 和 CIRCLE-seq 相同完整测试记录的逐行预测计算精确率–召回率曲线。为压缩文件，仅删除同一召回率下竖直线段的内部点，保留两端与所有折点。脚本重新积分并校验各条曲线的 AUPRC。 |
| [deep_ablation.csv](data/deep_ablation.csv) | 表 7、图 3 | DeepCRISPR 固定测试集，训练种子为 12345、23456、34567。保存整体 AUPRC 与宏 AP 的均值、样本标准差。宏 AP 在 24 条含阳性的导向序列上等权平均，差值区间比较各配置与完整表示。 |
| [regional_global_three_seeds.csv](data/regional_global_three_seeds.csv) | 表 8 | 固定配对组成计数，四组比较。归档含三个训练种子的 AUPRC、F1 均值及样本标准差。 |
| [model_macro_ap.csv](data/model_macro_ap.csv) | 表 9 | 四个模型在五项任务中的宏 AP。随机任务使用完整树模型，每条记录计分；其余任务使用纯序列特征，每个唯一序列对计分一次。 |
| [circle_thresholds.csv](data/circle_thresholds.csv) | 表 10 | 相同拟合、开发与测试记录，两模型的默认阈值及开发集选定阈值。 |
| [inference_times.csv](data/inference_times.csv)、[training_cost.csv](data/training_cost.csv) | 表 11、12 | 同机实测。编码加推理取三次总耗时的中位数，训练为同一折的一次拟合。缺测显示为破折号。 |
| [guide_validation_summary.csv](data/guide_validation_summary.csv) | 表 S4 | 树模型为三种子均值及样本标准差，三个序列网络各报告一次训练。去除 CRISOT、其派生统计和导向序列标识。宏平均仅含有阳性的导向序列（9、10、44 条）。 |
| [deep_ablation.csv](data/deep_ablation.csv)、[model_macro_ap_differences.csv](data/model_macro_ap_differences.csv)、[sequence_ablation_differences.csv](data/sequence_ablation_differences.csv) | 表 S6A–C | 导向序列配对差及 95% 区间。A 显示完整减对照（归档字段方向相反）；B 为 LightGBM 减 CRISPR-IP；C 为两种输入表示的三种子配对增量。 |
| [control_contrasts.csv](data/control_contrasts.csv) | 表 S5 | SITE-seq 汉明距离 ≤6、CIRCLE-seq 按 sgRNA 坐标查分及重复记录删减对照。差值方向统一为左列减右列，95% 区间通过导向序列的配对重采样计算。重复删减实验另附两组的三种子平均 AUPRC。 |

## 结果来源

`random_split.csv` 的 `source` 字段区分四种来源。分层随机划分的种子为 12345，阈值指标采用 0.5。同划分实验中的 AUPRC 采用 PR 曲线的梯形积分。

- `project_model` 为本研究训练的 LightGBM。S1 的该行是在指定子集上重新计分。
- `same_split_retrained` 为按相同外层划分重新训练的比较模型。DeepCRISPR 基线为从头监督训练的分类网络。CNN_std 和 CnnCrispr 在 CIRCLE-seq 上使用无缺口兼容子集。
- `official_checkpoint` 为使用 CRISPR-MBTF 官方权重在 DeepCRISPR 测试集上重算的指标。[官方仓库](https://github.com/JahanGit/CRISPR-MBTF)
- `paper_table3` 为原论文表 3 已发表的 SITE-seq、CIRCLE-seq 汇总值，保留原文三位小数。这两行没有本项目逐样本预测，测试样本数留空，仅列作参考。[原论文](https://doi.org/10.1093/bib/bbag216)

图 2 仅绘制具有逐行预测且覆盖完整测试集的模型。虚线为相应测试集的阳性比例。图 3 的误差线表示三个训练种子间的样本标准差。表 S5 中的 CIRCLE-seq 坐标对照保留 CRISOT，表 S4 的全部 LightGBM 对照移除 CRISOT，比较范围以各自实验为准。

表 S5 中 `circle_coordinate_lookup` 比较按对齐列号与按 sgRNA 非缺口碱基序号查分，均保留汇总特征。两组宏 AP 为 0.3716 和 0.3682，按“对齐列号减 sgRNA 碱基序号”计算的导向序列平均配对差为 0.0035，95% 区间为 [−0.0196, 0.0269]。`circle_guide_coordinates` 则固定按 sgRNA 碱基序号查分，比较保留与删除汇总特征，得到 0.3682 和 0.1994。两行均来自 CIRCLE-seq 按导向序列分组得到的折外预测，先合并同一序列对的多种对齐。从原实验汇总 `circle_group_summary.json` 的 `models` 项归档各模型的 `pair_metrics.macro_ap` 与导向序列配对差；原实验表为 `table04_circle_group.md`。

## SITE-seq 与 CIRCLE-seq 随机测试集的配对区间

这两项事后补充分析在查看完整测试集上的 AUPRC 后，分别选取同划分参评基线中该指标最高者。SITE-seq 上 LightGBM 减 R-CRISPR 的 AUPRC 差为 0.0582，95% 区间为 [0.0398, 0.0953]。CIRCLE-seq 上 LightGBM 减 CRISPR-IP 的差为 0.0146，95% 区间为 [−0.0047, 0.0657]。

已有两组 LightGBM 与基线测试预测时，在仓库根目录运行下方最后一条命令即可复算。若需重新生成模型预测，在主模型环境运行前两行，在[基线环境](../baselines/README.md)运行随后三行，最后切回主模型环境计算区间。

```bash
python model/run_benchmark.py --dataset site
python model/run_benchmark.py --dataset circle
python baselines/prepare_sources.py R-CRISPR CRISPR-IP
python baselines/train.py R-CRISPR site
python baselines/train.py CRISPR-IP circle
python results/random_split_paired.py
```

程序读取 `data/raw/` 中的两个数据集和 `outputs/model/`、`outputs/baselines/` 中的四份测试预测，核对数据、行号及标签。在 SITE-seq 的 9 条及 CIRCLE-seq 的 10 条导向序列内分别有放回抽取相同数量的导向序列，将对应的全部测试记录一同纳入两模型的计算。每次重新计算两模型在合并记录上的梯形 AUPRC，取 LightGBM 减基线的差值。以种子 12345 重复 10,000 次，使用差值的第 2.5 和第 97.5 百分位作为区间端点。区间反映给定测试划分、固定预测与选定基线时的导向序列抽样变异；重新训练和重新选择基线造成的变异未计入。结果写入 `outputs/paper/random_split_paired.json`。

## DeepCRISPR 主比较的配对区间

[配对区间归档](data/deep_paired.json)给出 LightGBM 与 CRISPR-MBTF 在同一批 30,647 条测试记录上的点估计和差值。整体 AUPRC 差值为 0.0460（LightGBM 减 CRISPR-MBTF），95% 百分位区间为 [0.0206, 0.0996]。归档还包含整体 AP、按导向序列等权的宏 AP 及其区间。

完成主数据和官方权重准备后，按以下顺序在仓库根目录运行。已有两个有效的测试分数文件时仅需第三条命令。MBTF 的依赖和权重准备方式见[基线说明](../baselines/README.md)。

```bash
python model/run_benchmark.py --dataset deepcrispr
python baselines/evaluate_mbtf.py --scope validation --predictions outputs/baselines/CRISPR-MBTF/deep/test_predictions.npz
python results/deep_paired.py
```

LightGBM 测试分数保存在 `outputs/model/deepcrispr_test_scores.npz`。脚本从冻结版 DeepCRISPR 数据重建种子 12345 的测试行并逐行核对双方标签，以导向序列前 20 位作为分组标识。在 29 条导向序列中有放回抽取 29 条，同一条导向序列在同一次抽样中出现的次数作为该组全部记录的权重，两模型始终使用相同抽样。使用固定种子 12345 重复 1,000 次，每次重新计算整体梯形 AUPRC、AP 和宏 AP。宏 AP 只对含阳性的导向序列等权汇总，原测试集共有 24 条。区间反映固定预测的导向序列抽样变异。结果写入 `outputs/paper/deep_paired.json`。

## 定稿统计量来源

表 8 与 S4 的树模型统计量来自三种子汇总 `three_seed_summary.json`；S6C 来自 `s4_audit.json` 中以导向序列为单位的配对结果。表 9 与 S6B 的随机划分行按共同测试行索引和标签核对四个模型的归档预测，再逐导向序列计算 AP；随机划分的差值区间以种子 12345 成对重采样 10,000 次。其余行取自各泛化任务的验证汇总，S6B 展示树模型减 CRISPR-IP 的差值。表 10 取自对应模型的同预算阈值评估记录，表 11、12 取自逐设备的服务器测速记录。表格命令只读取本目录的轻量归档，可离线运行。

`regional_global_ablation.csv` 和 `guide_validation.csv` 保留的是早期固定配置结果；定稿的表 8 和 S4 使用上方列出的三种子归档。
