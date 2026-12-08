# Data sources and checksums

From the repository root, run `python data/prepare.py --download` to fetch the four files required by the main LightGBM model. The script checks each file's size and SHA-256 digest before moving it to its final path. The [input manifest](manifest.json) lists the pinned download URL, expected size and checksum for every file.

| Path under `data/` | Source and use |
| --- | --- |
| `raw/deepcrispr.csv` | Combined DeepCRISPR dataset released by the CRISPR-MBTF authors as `all_data.csv`. [Zenodo archive](https://doi.org/10.5281/zenodo.16919378) |
| `raw/crisot_score_param.csv` | CRISOT position-specific scores from the same [Zenodo archive](https://doi.org/10.5281/zenodo.16919378). |
| `raw/site_seq.csv` | SITE-seq records with 23 alignment columns, distributed by CRISPR-MCA. [Pinned file](https://github.com/Yang-k955/CRISPR-MCA/blob/7f462530ff800f2d44259f496784354aeb201bc6/Data/DataSets/Mismatch/SITE.csv) |
| `raw/circle_seq.csv` | CIRCLE-seq records with 24 alignment columns, distributed by CRISPR-MCA. [Pinned file](https://github.com/Yang-k955/CRISPR-MCA/blob/7f462530ff800f2d44259f496784354aeb201bc6/Data/DataSets/Indel/CIRCLE_seq.csv) |
| `external/GUIDEseq_test.csv` | Optional GUIDE-seq candidate set from CrisprPr, used for cross-assay evaluation. [Pinned file](https://github.com/mochew/CrisprPr/blob/d207ce0b5e5f7c1d9ba47d5d0f19edc8f2beafc2/data/test_data/GUIDEseq_test.csv) |
| `external/MBTF_best_model.pth` | Optional CRISPR-MBTF checkpoint released for DeepCRISPR. [Pinned file](https://github.com/JahanGit/CRISPR-MBTF/blob/b70aca8bde8d492e83b48f7de394ee2594df1f85/model/MBTF_best_model.pth) |

## Optional inputs and offline verification

To include both optional inputs, run the first command below. To verify an existing installation offline, run the second.

```bash
python data/prepare.py --download --with-mbtf --with-guide-seq
python data/prepare.py --check --with-mbtf --with-guide-seq
```

If you already have the source files, supply one or more directories with `--from-dir`. The script accepts both the upstream filenames and the local filenames in the manifest. It verifies files that are already in place.

```bash
python data/prepare.py --from-dir /path/to/csvs --from-dir /path/to/weights --with-mbtf
```

For sources hosted with Git LFS, supply the downloaded data or weights. A Git LFS pointer fails the size and checksum checks. See the upstream releases for citation details and terms of use.
