# 数据来源与校验

在仓库根目录运行 `python data/prepare.py --download` 可准备主模型需要的四个文件。准备程序先下载到临时文件，核对字节数和 SHA-256 后再放入目标目录。每一项的固定版本、下载地址和哈希见[输入清单](manifest.json)。

| 文件 | 来源与用途 |
| --- | --- |
| `raw/deepcrispr.csv` | CRISPR-MBTF 作者发布的 DeepCRISPR 合并数据，原名 `all_data.csv`。[Zenodo](https://doi.org/10.5281/zenodo.16919378) |
| `raw/crisot_score_param.csv` | 同一归档中的 CRISOT 位置评分表。[Zenodo](https://doi.org/10.5281/zenodo.16919378) |
| `raw/site_seq.csv` | CRISPR-MCA 整理的 SITE-seq，23 列对齐。[固定版本](https://github.com/Yang-k955/CRISPR-MCA/blob/7f462530ff800f2d44259f496784354aeb201bc6/Data/DataSets/Mismatch/SITE.csv) |
| `raw/circle_seq.csv` | CRISPR-MCA 整理的 CIRCLE-seq，24 列对齐。[固定版本](https://github.com/Yang-k955/CRISPR-MCA/blob/7f462530ff800f2d44259f496784354aeb201bc6/Data/DataSets/Indel/CIRCLE_seq.csv) |
| `external/GUIDEseq_test.csv` | 可选。跨来源验证使用的 CrisprPr 外部候选集。[固定版本](https://github.com/mochew/CrisprPr/blob/d207ce0b5e5f7c1d9ba47d5d0f19edc8f2beafc2/data/test_data/GUIDEseq_test.csv) |
| `external/MBTF_best_model.pth` | 可选。作者发布的 DeepCRISPR 模型权重。[固定版本](https://github.com/JahanGit/CRISPR-MBTF/blob/b70aca8bde8d492e83b48f7de394ee2594df1f85/model/MBTF_best_model.pth) |

## 可选文件与离线准备

```bash
python data/prepare.py --download --with-mbtf --with-guide-seq
python data/prepare.py --check --with-mbtf --with-guide-seq
```

已有文件时可将下载选项替换为 `--from-dir`，后接存放文件的目录。多个来源目录可以重复传入，例如：

```bash
python data/prepare.py --from-dir /path/to/csvs --from-dir /path/to/weights --with-mbtf
```

程序识别清单中的仓库文件名和上游文件名，对已准备的文件只做校验。Git LFS 仓库请使用实际数据文件，清单可识别误下载的 LFS 指针文件。数据和权重的引用及使用条件见各上游发布页面。
