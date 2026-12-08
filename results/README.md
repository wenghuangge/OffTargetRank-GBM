# Manuscript tables and figures

Run these commands from the repository root. The first writes Tables 4–12 and Supplementary Tables S1, S4, S5 and S6 to `outputs/paper/tables.md` using only the Python standard library. To also generate Figures 2 and 3 as PNG and PDF, install Matplotlib and run the renderer without `--tables-only`. The renderer uses archived results and requires no model training.

```bash
python results/render.py --tables-only
python -m pip install "matplotlib>=3.6"
python results/render.py
```

Use `--out-dir` to change the output directory. The main performance tables use unrounded values to identify the best result among models evaluated on the same test records. For Figure 1, open the [editable architecture diagram](figure1_architecture.drawio) in diagrams.net.

## Which files support each result?

| Archived file | Manuscript item | What it contains |
| --- | --- | --- |
| [random_split.csv](data/random_split.csv) | Tables 4–6 and S1 | Metrics for the stratified record-level split, with each row marked by source. S1 covers the 66,376 CIRCLE-seq records compatible with a 23-position, gap-free input. |
| [random_split_paired.json](data/random_split_paired.json) | Text accompanying Tables 5–6 | Pooled trapezoidal AUPRC differences and paired intervals for LightGBM versus R-CRISPR on SITE-seq and versus CRISPR-IP on CIRCLE-seq. Includes test-set sizes and checksums for row indices and labels. |
| [figure2_pr.csv.gz](data/figure2_pr.csv.gz) | Figure 2 | Precision–recall curves from predictions on the full SITE-seq and CIRCLE-seq test sets. The archive omits interior points on vertical segments at the same recall, preserving the endpoints and all changes in direction. The rendering script integrates each curve and verifies its AUPRC. |
| [deep_ablation.csv](data/deep_ablation.csv) | Table 7 and Figure 3 | Means and sample standard deviations of pooled AUPRC and macro AP on the fixed DeepCRISPR test set across training seeds 12345, 23456 and 34567. Macro AP averages AP over 24 guides with positive candidates. Intervals compare each variant with the full representation. |
| [regional_global_three_seeds.csv](data/regional_global_three_seeds.csv) | Table 8 | Three-seed means and sample standard deviations of AUPRC and F1 for four feature sets. All four retain the pair-composition counts. |
| [model_macro_ap.csv](data/model_macro_ap.csv) | Table 9 | Macro AP for four models across five tasks using the fixed configurations. On the random splits the full LightGBM model scores each record. The other tasks compare sequence-only inputs and score each unique sequence pair once. |
| [circle_thresholds.csv](data/circle_thresholds.csv) | Table 10 | Two models evaluated on the same fitting, development and test records, using either the default threshold or the threshold selected on the development set. |
| [inference_times.csv](data/inference_times.csv), [training_cost.csv](data/training_cost.csv) | Tables 11–12 | Timings on the same machine. Encoding plus inference time is the median of three runs. Training time is for one fit on the same fold. A dash marks an unmeasured configuration. |
| [guide_validation_summary.csv](data/guide_validation_summary.csv) | Table S4 | Three-seed means and sample standard deviations for the tree models and one training run for each of the three sequence networks. The comparison omits CRISOT, its derived summaries and guide identifiers. Macro metrics include the 9 SITE-seq, 10 CIRCLE-seq or 44 GUIDE-seq guides with positive candidates. |
| [control_contrasts.csv](data/control_contrasts.csv) | Table S5 | Controls for the SITE-seq Hamming distance (≤6), CIRCLE-seq CRISOT score coordinates and duplicate training inputs. Differences are left minus right, with paired guide-level 95% bootstrap intervals. The deletion control also reports each variant's mean AUPRC over three seeds. |
| [deep_ablation.csv](data/deep_ablation.csv), [model_macro_ap_differences.csv](data/model_macro_ap_differences.csv), [sequence_ablation_differences.csv](data/sequence_ablation_differences.csv) | Tables S6A–C | Paired differences by guide and 95% intervals. A reports full representation minus ablated variant (the archive stores the reverse direction). B reports LightGBM minus CRISPR-IP. C compares two feature sets using paired differences averaged over three training seeds. |

## Interpreting the comparisons

The `source` field in `random_split.csv` identifies how each row was obtained. All same-split runs use split seed 12345. AUPRC is the trapezoidal area under the precision–recall curve. Threshold-based metrics use 0.5.

- `project_model` refers to LightGBM fitted in this study. Table S1 reports its scores restricted to the compatible subset.
- `same_split_retrained` identifies a baseline retrained on the same outer split. The DeepCRISPR baseline is its supervised classifier trained from scratch. On CIRCLE-seq, CNN_std and CnnCrispr use the subset with gap-free inputs.
- `official_checkpoint` identifies the DeepCRISPR metrics recomputed with the [CRISPR-MBTF authors' weights](https://github.com/JahanGit/CRISPR-MBTF).
- `paper_table3` identifies the SITE-seq and CIRCLE-seq summary metrics quoted from Table 3 of the [CRISPR-MBTF paper](https://doi.org/10.1093/bib/bbag216). They retain the authors' three-decimal precision. The rows serve as literature references and leave test-set size blank because this project has no per-record predictions for those runs.

Figure 2 includes models with per-record predictions for the full test set. The dashed line shows that test set's positive fraction. Error bars in Figure 3 show the sample standard deviation across three training seeds.

The CIRCLE-seq coordinate controls in Table S5 retain CRISOT. The LightGBM models in Table S4 use sequence-only features. In Table S5, `circle_coordinate_lookup` compares two ways to look up CRISOT scores while retaining the summary features. Indexing by alignment column gave macro AP 0.3716, and indexing by ungapped sgRNA position gave 0.3682. The paired difference across guides, calculated before rounding, was 0.0035 (95% interval −0.0196 to 0.0269). The next control, `circle_guide_coordinates`, holds indexing by ungapped sgRNA position fixed and compares including versus omitting summary features (0.3682 versus 0.1994).

Both controls use out-of-fold predictions from CIRCLE-seq folds grouped by guide and average alternative alignments of a sequence pair before evaluation. The archived values come from `models` in the original experiment summary `circle_group_summary.json`, specifically `pair_metrics.macro_ap` and the paired differences by guide. The corresponding original experiment table was `table04_circle_group.md`.

## Paired AUPRC intervals on SITE-seq and CIRCLE-seq

These post hoc comparisons used the same-split baseline with the highest observed full-test-set AUPRC on each dataset. LightGBM exceeded R-CRISPR by 0.0582 on SITE-seq (95% interval 0.0398 to 0.0953). Its difference from CRISPR-IP on CIRCLE-seq was 0.0146 (−0.0047 to 0.0657).

If the four test prediction files are already available, run only the last command below. To generate the predictions, run the first two commands in the main model environment, the next three in the [baseline environment](../baselines/README.md), then return to the main environment for the interval calculation.

```bash
python model/run_benchmark.py --dataset site
python model/run_benchmark.py --dataset circle
python baselines/prepare_sources.py R-CRISPR CRISPR-IP
python baselines/train.py R-CRISPR site
python baselines/train.py CRISPR-IP circle
python results/random_split_paired.py
```

The script reads both datasets from `data/raw/` and the four prediction files from `outputs/model/` and `outputs/baselines/`. After it verifies data, row indices and labels, it samples guides with replacement, drawing nine guides on SITE-seq and ten on CIRCLE-seq. Each draw includes all test records for the sampled guides and uses the same guide multiplicities for both models. It recomputes pooled trapezoidal AUPRC for each model and takes the difference (LightGBM minus baseline).

The script uses seed 12345 and 10,000 draws. The 2.5th and 97.5th percentiles give the interval endpoints. The intervals describe variation from resampling guides, conditional on the split, predictions and selected baseline. Variation from retraining or reselecting the baseline is outside this calculation. Results are written to `outputs/paper/random_split_paired.json`.

## Paired interval on DeepCRISPR

The [archived comparison](data/deep_paired.json) contains point estimates and differences for LightGBM and CRISPR-MBTF on the same 30,647 test records. The pooled AUPRC difference (LightGBM minus CRISPR-MBTF) was 0.0460, with a 95% percentile interval of 0.0206 to 0.0996. The archive also reports pooled AP and macro AP with their paired intervals.

Prepare the main inputs and official checkpoint, then run the commands below. If you already have both test prediction files, run only the third command. The [baseline guide](../baselines/README.md) lists the CRISPR-MBTF dependencies and checkpoint preparation steps.

```bash
python model/run_benchmark.py --dataset deepcrispr
python baselines/evaluate_mbtf.py --scope validation --predictions outputs/baselines/CRISPR-MBTF/deep/test_predictions.npz
python results/deep_paired.py
```

The LightGBM scores are saved to `outputs/model/deepcrispr_test_scores.npz`. The comparison script reconstructs the test rows from the pinned DeepCRISPR dataset using split seed 12345. It checks both models' labels row by row and groups records by the first 20 guide positions. Each draw samples 29 guides with replacement from the 29 test guides. A guide's multiplicity weights all of its records equally for both models.

With seed 12345, the script draws 1,000 samples and recomputes pooled trapezoidal AUPRC, pooled AP and macro AP in each one. Macro AP averages over guides with positive candidates, of which there are 24 in the original test set. The resulting intervals describe guide-sampling variation for the fixed predictions. Output is written to `outputs/paper/deep_paired.json`.

## Provenance of the archived summaries

The tree-model results in Tables 8 and S4 come from the original three-seed summary, `three_seed_summary.json`. Table S6C uses the paired guide-level comparisons from `s4_audit.json`. For the random-split rows in Tables 9 and S6B, the archived predictions for the four models were matched on test row indices and labels before calculating AP for each guide. The paired intervals for these rows use 10,000 bootstrap draws with seed 12345. The remaining rows come from the generalization experiments. Table S6B consistently reports LightGBM minus CRISPR-IP.

Table 10 comes from the shared-budget threshold comparison. Tables 11 and 12 come from server measurements by device. The renderer reads only the lightweight files in this directory and can run offline. The files `regional_global_ablation.csv` and `guide_validation.csv` retain earlier fixed-configuration results. The final Tables 8 and S4 use the three-seed archives identified above.
