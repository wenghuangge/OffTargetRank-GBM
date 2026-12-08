# Deep learning baselines

Run the commands below from the repository root. The main comparisons use a label-stratified, record-level split with 80% of records for training and 20% for testing (split seed 12345). Each training script reconstructs the split from the original row order and verifies the test row indices and their labels against the archived SHA-256 digests. Early stopping uses training loss.

## Models and test coverage

| Model | DeepCRISPR | SITE-seq | CIRCLE-seq |
| --- | --- | --- | --- |
| CRISPR-MBTF | Evaluated from the authors' checkpoint | Reported in the original paper | Reported in the original paper |
| CRISPR-IP | Retrained | Retrained | Retrained |
| CRISPR-Net, R-CRISPR | — | Retrained | Retrained |
| CNN_std, CnnCrispr | Retrained | Retrained | Retrained on the compatible subset (23 positions, no gaps) |
| DeepCRISPR, CRISPR-DIPOFF, AttnToMismatch | Retrained | — | — |

The full CIRCLE-seq test set contains 116,990 records. Of these, 66,376 satisfy the input requirements of CNN_std and CnnCrispr. For these two models, the scripts first make the original stratified split, then filter each partition for compatible records. Prediction files retain original test row indices so models can be compared on the same candidates.

The DeepCRISPR baseline trains the authors' classifier from scratch with supervision. For CnnCrispr, the DeepCRISPR run fits GloVe embeddings using only training records. The SITE-seq and CIRCLE-seq runs use the released embeddings. R-CRISPR and CNN_std use the baseline implementations in CRISPR-M.

## Evaluate the CRISPR-MBTF checkpoint

Install the PyTorch dependencies in a Python 3.12 environment and download the inputs. If you already prepared the data and weights, start with the file check.

```bash
python -m pip install -r baselines/requirements-torch.txt
python data/prepare.py --download --with-mbtf
python baselines/evaluate_mbtf.py --check-files
python baselines/evaluate_mbtf.py
```

The evaluator verifies the SHA-256 digest of `data/external/MBTF_best_model.pth` and runs inference on the 30,647 DeepCRISPR test records. It defaults to a single CPU thread. Six metrics are written to `outputs/baselines/CRISPR-MBTF/deep/metrics.json` and the row indices, labels and scores to `test_predictions.npz` in the same directory.

For SITE-seq and CIRCLE-seq, the original authors trained separate two-branch models. Their checkpoints were unavailable to this study, so the manuscript quotes the results from Table 3 of the original paper. [CRISPR-MBTF paper](https://doi.org/10.1093/bib/bbag216)

## Retrain a baseline on the fixed split

CRISPR-DIPOFF and AttnToMismatch use PyTorch. The other retraining scripts use TensorFlow/Keras, which can be installed in a separate Python 3.12 environment. For example, to train CRISPR-Net on SITE-seq, run the following commands.

```bash
python -m pip install -r baselines/requirements-tensorflow.txt
python data/prepare.py --download
python baselines/prepare_sources.py CRISPR-Net
python baselines/train.py CRISPR-Net site --check-only
python baselines/train.py CRISPR-Net site
```

The two positional arguments to `train.py` are the model name and dataset (`deep`, `site` or `circle`). The table above lists supported combinations. Retraining defaults to a single CPU thread. With a compatible GPU backend installed, add `--device cuda` to run on a CUDA device. Hardware, numerical libraries and software versions can affect retraining results. The training seeds are 12345 for CRISPR-DIPOFF, 0 for AttnToMismatch and 123 for the other retrained models.

On DeepCRISPR, CnnCrispr uses all 122,586 training records for fitting. It monitors training loss with a minimum improvement of 0.0001 and a patience of 10 epochs, restores the best weights under this rule and caps training at 20 epochs. The archived run completed all 20 epochs.

The source preparation script fetches the encoders, network definitions and embeddings from the upstream commits in the [source manifest](sources.json). It verifies each file's SHA-256 digest and stores it under `data/external/`, which Git ignores. To prepare all models or verify existing files offline, run the corresponding command below.

```bash
python baselines/prepare_sources.py
python baselines/prepare_sources.py --check-only
```

Each retraining run saves its split, weights, predictions and metrics under `outputs/baselines/<model>/<dataset>/`. In a completed run, `result.json` contains the metrics and `test_predictions.npz` contains the original row indices (`rows`), labels (`y`) and positive-class scores (`p`). The scripts skip completed runs in the same output directory. Move a completed run to another location before repeating it if you want to keep both results.

## Upstream implementations

The [official CRISPR-MBTF repository](https://github.com/JahanGit/CRISPR-MBTF) provides the three-branch DeepCRISPR checkpoint. The [source manifest](sources.json) lists the repositories, commits, file paths and checksums for CRISPR-IP, CRISPR-Net, CnnCrispr, DeepCRISPR, CRISPR-DIPOFF, AttnToMismatch and the two baselines from CRISPR-M. The training scripts apply this manuscript's data splits, sampling and early-stopping rules. Third-party files are distributed by the upstream projects under their respective licenses.
