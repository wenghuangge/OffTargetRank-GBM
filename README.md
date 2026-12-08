# OffTargetRank-GBM

OffTargetRank-GBM is the code and results repository for *Ranking CRISPR-Cas9 Off-Target Sites with Gradient-Boosted Trees: Evaluating Regional and Sequence-Wide Features Across Guides and Assays*. The study asks how much regional and sequence-wide summaries add to position-level features in LightGBM, and how the resulting rankings compare with those of deep sequence models on new guides and across assays.

## Reproduce the manuscript tables

From the repository root, run the following command with Python 3. It reads the archived results and requires only the standard library.

```bash
python3 results/render.py --tables-only
```

Open `outputs/paper/tables.md` for Tables 4–12 and Supplementary Tables S1, S4, S5 and S6. Tables 8 and S4 summarize three training seeds for LightGBM. Table 9 compares four models using their fixed configurations. The [results guide](results/README.md) maps each table to its source files and explains how to regenerate Figures 2 and 3.

## Train and evaluate LightGBM

The commands below prepare the inputs and reproduce the DeepCRISPR random-split benchmark. Python 3.12 is recommended. On macOS, install the OpenMP runtime with `brew install libomp` if it is missing.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data/prepare.py --download
python model/run_benchmark.py --dataset deepcrispr
```

Use `--dataset site` for SITE-seq, `--dataset circle` for CIRCLE-seq, or `--dataset all` to run all three in sequence. Each fit uses one CPU thread. To verify existing input files against the archived checksums, run `python data/prepare.py --check`. The training script writes the fitted model, a metrics JSON file and an NPZ file containing test row indices, labels and scores to `outputs/model/`.

### Results on the fixed random splits

| Dataset | Features | Positive-class weight | Trees | Test records | AUPRC | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepCRISPR | 312 | 5 | 653 | 30,647 | 0.8285 | 0.7570 |
| SITE-seq | 222 | 20 | 701 | 43,547 | 0.8796 | 0.7481 |
| CIRCLE-seq | 229 | 20 | 1,200 | 116,990 | 0.7592 | 0.6070 |

Each dataset uses an 80/20 record-level split stratified by label (seed 12345). The model combines position-level features with regional and sequence-wide summaries, CRISOT scores and, for DeepCRISPR, epigenetic tracks. AUPRC is the trapezoidal area under the precision–recall curve across all test records. F1 uses a score threshold of 0.5.

The training command uses the settings in the table. To repeat parameter selection within the training set, run:

```bash
python model/run_benchmark.py --dataset deepcrispr --select-parameters
```

This command sets aside 20% of the training records for validation (seed 12346). For each candidate positive-class weight, early stopping selects the number of trees using validation average precision (AP). On DeepCRISPR, the script then selects among weights 5, 10, 20, 30 and 50 using validation trapezoidal AUPRC. SITE-seq and CIRCLE-seq use a fixed weight of 20. Selection results are saved to `outputs/model/*_selection.json`.

## Baselines and additional experiments

| To reproduce or inspect | Start here |
| --- | --- |
| Dataset versions, download options and SHA-256 checksums | [Data guide](data/README.md) |
| CRISPR-MBTF checkpoint evaluation and same-split baseline training | [Baseline guide](baselines/README.md) |
| Feature ablations, held-out guides, cross-assay transfer and duplicate-input controls | [Experiment guide](experiments/README.md) |
| Tables, figures, metric definitions and paired comparisons | [Results guide](results/README.md) |

For DeepCRISPR, the CRISPR-MBTF metrics were recomputed from the authors' checkpoint on the same test records. The SITE-seq and CIRCLE-seq entries for CRISPR-MBTF are reference values from Table 3 of its original paper. For CIRCLE-seq, Table 6 covers the full test set, and Table S1 reports models evaluated on the subset compatible with 23-position, gap-free inputs. Each archived row identifies its source and test population. [Random-split results](results/data/random_split.csv) · [CRISPR-MBTF paper](https://doi.org/10.1093/bib/bbag216)

The repository tracks source code, the input manifest and the archived results. Downloaded datasets go in `data/raw/`, optional external inputs and checkpoints in `data/external/`, and generated files in `outputs/`. Git ignores these directories.
