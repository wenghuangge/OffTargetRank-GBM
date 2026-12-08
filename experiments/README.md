# Ablations and generalization experiments

These experiments share the [main model's feature construction and parameter settings](../model/run_benchmark.py). Run the commands from the repository root after preparing the inputs and installing the dependencies described in the [main README](../README.md). LightGBM and its numerical libraries default to one CPU thread.

## Choose a task and feature set

Each invocation of `experiments/run.py` evaluates one dataset and one feature set. Omit `--variant` to list the available variants. Supply a variant without `--run` to inspect fold sizes. Add `--run` to train. The output directory is `outputs/experiments/<task>/<dataset>/<variant>/<training-seed>/`. It contains input checksums, train and test row indices for each fold, labels, predictions and summary metrics. To repeat a run whose directory already exists, choose a new `--output-dir`.

| Task | Dataset | Manuscript comparison | Variants |
| --- | --- | --- | --- |
| `ablation` | `deepcrispr` | Table 7. Fixed random test set, averaged over three training seeds | `full`, `no_summary`, `no_epi`, `no_crisot`, `no_guide_id` and three `epi_*` encodings |
| `ablation` | `site`, `circle` | Table 8. Four random-split feature sets, each retaining the 36 pair-composition counts | `no_summary`, `global_only`, `regional_only`, `full` |
| `unseen` | `site`, `circle` | Table S4. Five folds grouped by guide, with a fixed tree count for LightGBM | `position`, `global`, `regional`, `CRISPR-Net` |
| `transfer` | `site` | Table S4. Train on SITE-seq and test on GUIDE-seq | Same as `unseen` |
| `overlap` | `circle` | Table S5. Three training sets evaluated on the same CIRCLE-seq test records | `original`, `purge_exact`, `matched_removal` |
| `support` | `site` | Table S5. Restrict both training and test records to Hamming distance ≤6 across the first 20 alignment columns | `with_sums`, `without_sums` |
| `coordinates` | `circle` | Table S5. Retain CRISOT, look up scores by ungapped sgRNA position and compare the two feature sets | `with_sums`, `without_sums` |

### Random splits

Each variant uses the main experiment's tree count, positive-class weight and stratified 80/20 split. For example, these commands fit and compare two SITE-seq models that differ in whether they include sequence-wide sums.

```bash
python experiments/run.py ablation --dataset site --variant global_only --run
python experiments/run.py ablation --dataset site --variant no_summary --run
python experiments/compare.py ablation --dataset site --left global_only --right no_summary
```

For the DeepCRISPR ablation and the CIRCLE-seq overlap experiment, run each variant with `--seed 12345`, `--seed 23456` and `--seed 34567` before running the comparison script. For other LightGBM tasks the runner accepts seed 12345. To reproduce Tables 8 and S4, render the [archived three-seed summaries](../results/README.md).

Random-split AUPRC uses trapezoidal integration over the precision–recall curve for the original test records. For paired comparisons across three training seeds, the script first averages each guide's AP across seeds, then resamples guides with the same draws for both variants.

### Unseen guides and cross-assay transfer

```bash
python experiments/run.py unseen --dataset circle --variant regional
python experiments/run.py unseen --dataset circle --variant regional --run
python data/prepare.py --download --with-guide-seq
python experiments/run.py transfer --dataset site --variant position --run
```

The transfer task trains on SITE-seq. The external GUIDE-seq input defaults to `data/external/GUIDEseq_test.csv`. Use `--external` to supply its path. The script excludes test guides that occur in any of the three main datasets, so it also needs the DeepCRISPR and CIRCLE-seq inputs. [Pinned GUIDE-seq dataset from CrisprPr](https://github.com/mochew/CrisprPr/blob/d207ce0b5e5f7c1d9ba47d5d0f19edc8f2beafc2/data/test_data/GUIDEseq_test.csv)

The `unseen` and `transfer` tasks omit CRISOT scores, their derived summaries and guide identifiers. Starting from position-level features, `global` adds pair-composition counts and sequence-wide sums. The `regional` variant also adds regional sums. The evaluator averages the predictions for alternative alignments of the same guide–candidate pair. It then computes macro AP and macro Recall@K over guides with at least one positive candidate. After filtering, the transfer experiment contains 187,330 training pairs and 1,163,904 test pairs. Of the 57 test guides, 44 contribute to the macro metrics.

The [fold assignments](guide_folds.json) specify the test and inner development guides for folds 0–4, covering nine SITE-seq guides and ten CIRCLE-seq guides. Each guide is identified by the SHA-256 digest of its sequence after removal of alignment gaps and the PAM. LightGBM and CRISPR-Net use the same assignments in their respective environments. Only the `support` and `coordinates` tasks use the inner development guides to select the tree count.

Regenerating the splits with the same seed and scikit-learn 1.8.0 produced a different set of test guides at every original fold number on both datasets. Loading the archived assignments reproduced the original training and test indices for all ten folds under both scikit-learn 1.6.1 and 1.8.0. The inner fitting and development indices for `support` and `coordinates` were also checked against the archive.

To fit CRISPR-Net, prepare the TensorFlow environment, encoder and model definition using the [baseline instructions](../baselines/README.md), then use `--variant CRISPR-Net`. This variant uses training seed 123 and monitors training loss for early stopping, with a cap of 100 epochs.

### Controls for input overlap, distance and score coordinates

The `overlap` task uses the same CIRCLE-seq random test set for all three training seeds. The `purge_exact` variant removes the 811 training records whose aligned inputs also occur in the test set. The `matched_removal` variant removes the same number of records at random within each guide and label group. Each original test record contributes one prediction to the evaluation.

The `support` and `coordinates` tasks use five folds grouped by guide. Within each outer training set, the script holds out guides to select the tree count by macro AP, then refits on all outer training records. Both feature configurations retain the 36 pair-composition counts. The SITE-seq distance control drops CRISOT. The CIRCLE-seq coordinate control retains CRISOT and averages scores across alignments of each unique sequence pair.

```bash
python experiments/run.py support --dataset site --variant with_sums --run
python experiments/run.py support --dataset site --variant without_sums --run
python experiments/compare.py support --dataset site --left with_sums --right without_sums
```

`compare.py` reports the left variant minus the right variant. Its 95% intervals come from a paired guide-level bootstrap of fixed predictions and apply to the macro metrics. For multi-seed runs, it also reports the mean and sample standard deviation of pooled AUPRC. Additional original training logs are held in the authors' experiment archive.
