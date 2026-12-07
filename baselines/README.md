# 深度模型对照

所有命令在仓库根目录执行。主表使用记录级分层随机划分，固定划分种子为 12345。训练集占 80%，测试集占 20%。训练前，程序按论文原始行顺序重建测试集，并将测试索引和标签与存档的 SHA-256 核对。不会使用测试集选轮数。

## 模型与比较范围

| 模型 | DeepCRISPR | SITE-seq | CIRCLE-seq |
| --- | --- | --- | --- |
| CRISPR-MBTF | 作者权重推理复评 | 文献参考 | 文献参考 |
| CRISPR-IP | 重训 | 重训 | 重训 |
| CRISPR-Net、R-CRISPR | — | 重训 | 重训 |
| CNN_std、CnnCrispr | 重训 | 重训 | 仅兼容 23 位无缺口的子集 |
| DeepCRISPR、CRISPR-DIPOFF、AttnToMismatch | 重训 | — | — |

CIRCLE-seq 的完整测试集有 116,990 条，兼容子集有 66,376 条。训练与测试都先保留原分层划分，再按编码兼容性筛选。各模型的预测文件保留原始测试行号，以便在同一批候选上比较。基准中的 DeepCRISPR 从头监督训练作者分类网络。CnnCrispr 在 DeepCRISPR 上仅用训练记录拟合 GloVe，另外两个数据集使用公开嵌入。R-CRISPR 和 CNN_std 使用 CRISPR-M 仓库的比较实现。

## 作者权重复评

在 Python 3.12 环境中安装依赖，再准备数据和 CRISPR-MBTF 官方权重。若已从根目录准备命令完成这一步，可直接检查文件。

```bash
python -m pip install -r baselines/requirements-torch.txt
python data/prepare.py --download --with-mbtf
python baselines/evaluate_mbtf.py --check-files
python baselines/evaluate_mbtf.py
```

作者 checkpoint 放在 `data/external/MBTF_best_model.pth`。复评时先校验其 SHA-256，然后在 DeepCRISPR 的 30,647 条测试记录上计算指标。程序默认使用单线程 CPU，将六项指标写入 `outputs/baselines/CRISPR-MBTF/deep/metrics.json`，行号、标签及概率写入同一目录的 `test_predictions.npz`。作者在 SITE-seq 和 CIRCLE-seq 上分别训练过双分支模型，这两份权重未取得，论文对应的两个对照值来自其表 3。

## 同划分重训

PyTorch 用于 DIPOFF 和 AttnToMismatch。其余重训入口使用 TensorFlow/Keras。TensorFlow 可使用独立的 Python 3.12 环境。下例在 SITE-seq 上训练 CRISPR-Net。

```bash
python -m pip install -r baselines/requirements-tensorflow.txt
python data/prepare.py --download
python baselines/prepare_sources.py CRISPR-Net
python baselines/train.py CRISPR-Net site --check-only
python baselines/train.py CRISPR-Net site
```

`train.py` 的两个位置参数分别是模型名和数据集（`deep`、`site` 或 `circle`）。支持的组合见上表。默认单线程 CPU，训练损失用于早停。需在已有 CUDA 的机器上重跑时可追加 `--device cuda`，并在对应环境中安装可用的 GPU 后端。设备、数值库和软件版本可能影响重训成绩。DIPOFF 和 AttnToMismatch 的训练种子分别为 12345 和 0，其余同划分重训使用 123。

CnnCrispr 在 DeepCRISPR 上使用全部 122,586 条训练记录，另无内部验证集。每轮监控训练损失，最小改善量为 0.0001，容忍 10 轮，训练结束时恢复该规则选出的最佳权重，最多训练 20 轮。论文存档的这次训练实际完成了 20 轮。

`prepare_sources.py` 按 [来源清单](sources.json) 从上游固定 Git 提交下载所需的编码器、网络定义或嵌入，并逐文件校验 SHA-256。文件保存在忽略目录 `data/external/`。可以一次准备所有模型，或离线核对已有文件。

```bash
python baselines/prepare_sources.py
python baselines/prepare_sources.py --check-only
```

每次训练的指标、划分、权重和逐条预测写入 `outputs/baselines/模型名/数据集/`。训练成功后可读取 `result.json` 及 `test_predictions.npz`（`rows` 为原始行号，`y` 为标签，`p` 为阳性分数）。相同输出目录已有结果时，训练入口会跳过。若要保留旧结果并重新训练，先将该次运行目录移到其他位置。

## 上游实现

- [官方 CRISPR-MBTF](https://github.com/JahanGit/CRISPR-MBTF) 提供 DeepCRISPR 主结果对应的三分支权重。
- CRISPR-IP、CRISPR-Net、CnnCrispr、DeepCRISPR、CRISPR-DIPOFF 和 AttnToMismatch 的原实现，以及 CRISPR-M 的两个比较模型，均在 [sources.json](sources.json) 中列出 GitHub 仓库、提交、文件和摘要。训练入口保留本论文的划分、采样与早停设置。第三方源文件从对应项目获取，适用各上游项目的许可条款。
