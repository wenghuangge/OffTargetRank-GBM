"""Data and feature protocols used in the manuscript's ablation and validation tables."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import run_benchmark as benchmark

GUIDE_COLUMNS = {"deepcrispr": "target_dna", "site": "on_seq", "circle": "sgRNA_seq"}
DEEP_VARIANTS = (
    "full",
    "no_epi",
    "no_crisot",
    "no_summary",
    "no_guide_id",
    "epi_equal_author",
    "epi_equal_correct",
    "epi_joint_state",
)
RANDOM_VARIANTS = ("full", "no_summary", "global_only", "regional_only")
VALIDATION_VARIANTS = ("position", "global", "regional", "CRISPR-Net")


def variants_for(task, dataset):
    if task == "ablation":
        return DEEP_VARIANTS if dataset == "deepcrispr" else RANDOM_VARIANTS
    if task == "overlap":
        return ("original", "purge_exact", "matched_removal")
    if task in ("support", "coordinates"):
        return ("with_sums", "without_sums")
    return VALIDATION_VARIANTS


def canonical_guide(column):
    return (
        column.str.upper()
        .str.replace("_", "-", regex=False)
        .str.replace("-", "", regex=False)
        .str[:-3]
    )


def clean_external(frame):
    """Filter each domain and resolve labels using the same 20-nt guide/23-nt DNA key."""
    keep = frame.guide.str.fullmatch("[ACGT]{20}[ACGTN]{3}") & frame.off_seq.str.fullmatch(
        "[ACGT]{23}"
    )
    frame = frame.loc[keep].copy()
    guide = frame.guide.str[:20]
    g = np.frombuffer("".join(guide).encode("ascii"), dtype=np.uint8).reshape(-1, 20)
    d = np.frombuffer("".join(frame.off_seq).encode("ascii"), dtype=np.uint8).reshape(-1, 23)
    distance = np.sum(g != d[:, :20], axis=1)
    frame["pair"] = guide + "|" + frame.off_seq
    frame = frame.loc[(distance >= 1) & (distance <= 6)]
    eligible = frame.groupby("pair", sort=False)["label"].transform("nunique") == 1
    return frame.loc[eligible].drop_duplicates("pair")


def load_inputs(task, dataset, data, external):
    filename = benchmark.CONFIGS[dataset]["data_file"]
    col = GUIDE_COLUMNS[dataset]
    frame = pd.read_csv(data / filename)
    frame["origin_row"] = np.arange(len(frame))
    if task == "transfer":
        source = clean_external(frame.rename(columns={col: "guide"}))
        target = pd.read_csv(external).rename(columns={"sg": "guide", "DNA": "off_seq"})
        target["origin_row"] = np.arange(len(target))
        known = set(canonical_guide(frame[col]))
        for name in ("circle", "deepcrispr"):
            column = GUIDE_COLUMNS[name]
            value = pd.read_csv(data / benchmark.CONFIGS[name]["data_file"], usecols=[column])
            known.update(canonical_guide(value[column]))
        target = clean_external(target.loc[~target.guide.str[:20].isin(known)])
        n_source = len(source)
        frame = pd.concat([source, target], ignore_index=True)
        return frame, "guide", n_source
    return frame, col, None


def row_keys(frame, col):
    guides = canonical_guide(frame[col])
    target = (
        frame.off_seq.str.upper()
        .str.replace("_", "-", regex=False)
        .str.replace("-", "", regex=False)
    )
    # The fixed random CIRCLE control uses the exact raw alignment strings as its input key.
    exact = pd.util.hash_pandas_object(frame[[col, "off_seq"]], index=False).to_numpy()
    return guides.to_numpy(str), (guides + "|" + target).to_numpy(str), exact


def select_folds(task, variant, frame, col, boundary, seed):
    y = frame.label.to_numpy(int)
    guides, pairs, exact = row_keys(frame, col)
    rows = np.arange(len(y))
    if task == "transfer":
        train, test = rows[:boundary], rows[boundary:]
        if np.intersect1d(guides[train], guides[test]).size:
            raise ValueError("Transfer test contains training guides")
        return [(train, test, None, None)]
    if task in ("ablation", "overlap"):
        train, test = train_test_split(rows, test_size=0.2, stratify=y, random_state=12345)
        if task == "overlap" and variant in ("purge_exact", "matched_removal"):
            remove = np.isin(exact[train], exact[test])
            if variant == "matched_removal":
                matched = np.zeros(len(train), dtype=bool)
                rng = np.random.default_rng(seed)
                for guide in np.unique(guides[train]):
                    for label in (0, 1):
                        subset = np.flatnonzero((guides[train] == guide) & (y[train] == label))
                        matched[rng.choice(subset, int(remove[subset].sum()), replace=False)] = True
                remove = matched
            train = train[~remove]
        return [(train, test, None, None)]
    labels = pd.DataFrame({"exact": exact, "pair": pairs, "label": y})
    conflict_exact = labels.groupby("exact").label.transform("nunique") > 1
    conflict_pair = labels.groupby("pair").label.transform("nunique") > 1
    clean = rows[~(conflict_exact | conflict_pair | labels.exact.duplicated())]
    # Assigned by guide in the archived experiment. Loading the paper's assignments
    # also gives both learners identical folds when they use different sklearn versions.
    dataset = {"on_seq": "site", "sgRNA_seq": "circle"}[col]
    assignments = json.loads(Path(__file__).with_name("guide_folds.json").read_text())[dataset]
    by_digest = {
        hashlib.sha256(guide.encode("ascii")).hexdigest(): guide
        for guide in np.unique(guides[clean])
    }
    held_out = [digest for fold in assignments for digest in fold["test"]]
    if len(held_out) != len(set(held_out)) or set(held_out) != set(by_digest):
        raise ValueError(f"Guide identifiers do not match the published five folds for {dataset}")
    folds = []
    if task == "support":
        left = np.frombuffer("".join(frame[col].str[:20]).encode(), dtype=np.uint8).reshape(-1, 20)
        right = np.frombuffer("".join(frame.off_seq.str[:20]).encode(), dtype=np.uint8).reshape(
            -1, 20
        )
        allowed = (left != right).sum(axis=1) <= 6
    for fold in assignments:
        test_mask = np.isin(guides[clean], [by_digest[h] for h in fold["test"]])
        train, test = clean[~test_mask], clean[test_mask]
        fit = dev = None
        if task in ("coordinates", "support"):
            if not set(fold["development"]).isdisjoint(fold["test"]):
                raise ValueError("Development and test guide assignments overlap")
            dev_mask = np.isin(guides[train], [by_digest[h] for h in fold["development"]])
            fit, dev = train[~dev_mask], train[dev_mask]
            if task == "support":
                train, test, fit, dev = [s[allowed[s]] for s in (train, test, fit, dev)]
        folds.append((train, test, fit, dev))
    return folds


def build_features(task, dataset, variant, frame, col, table):
    if dataset == "deepcrispr":
        x, _, names, cat = benchmark.build_deepcrispr_features(frame, table)
    else:
        x, _, names, cat = benchmark.build_external_features(frame, col, "off_seq", table)
    cat_names = {names[i] for i in cat}
    if variant.startswith("epi_"):
        # Preserve the channel ordering of the original published ablation.
        epi = x[:, 69:253].reshape(-1, 23, 8)
        if variant == "epi_equal_author":
            values = epi[:, :, ::2] == epi[:, :, 1::2]
        elif variant == "epi_equal_correct":
            values = epi[:, :, :4] == epi[:, :, 4:]
        else:
            values = 2 * epi[:, :, :4] + epi[:, :, 4:]
        new_names = [f"epi_new_{i}_{j}" for i in range(23) for j in range(4)]
        x = np.concatenate([x[:, :69], values.reshape(-1, 92), x[:, 253:]], axis=1)
        names = names[:69] + new_names + names[253:]
        if variant == "epi_joint_state":
            cat_names.update(new_names)
    if task == "coordinates":
        length = len(frame.iloc[0][col])
        guide = benchmark.encode_fixed(frame[col], length, benchmark.EXTERNAL_ALPHABET)
        off = benchmark.encode_fixed(frame.off_seq, length, benchmark.EXTERNAL_ALPHABET)
        position = np.cumsum(guide != 4, axis=1) - 1
        valid = (guide != 4) & (position >= 0) & (position < 20)
        lookup = benchmark.make_crisot_lookup(table, benchmark.EXTERNAL_ALPHABET, 36)
        scores = lookup[guide.astype(int) * 6 + off, np.clip(position, 0, 19)] * valid
        for i, name in enumerate(names):
            if name == "crisot_total":
                x[:, i] = scores.sum(axis=1)
            elif name.startswith("crisot_sum_"):
                lo, hi = map(int, name.split("_")[-2:])
                x[:, i] = scores[:, lo:hi].sum(axis=1)
            elif name.startswith("crisot_"):
                x[:, i] = scores[:, int(name.split("_")[-1])]
    grouped = task in ("unseen", "transfer", "coordinates", "support")
    remove_prior = task in ("unseen", "transfer", "support") or variant == "no_crisot"
    remove_regions = variant in ("without_sums", "no_summary", "global_only", "position", "global")
    remove_totals = variant in ("without_sums", "no_summary", "regional_only", "position")
    keep = []
    for i, name in enumerate(names):
        if (grouped or variant == "no_guide_id") and name == "guide_id":
            continue
        if remove_prior and name.startswith("crisot"):
            continue
        if (remove_regions and "_sum_" in name) or (remove_totals and name.endswith("_total")):
            continue
        if variant == "position" and name.startswith("pair_count_"):
            continue
        if variant == "no_epi" and name.startswith("epi_"):
            continue
        keep.append(i)
    selected = [names[i] for i in keep]
    if len(keep) != len(names):
        x = x[:, keep]
    return x, selected, [j for j, name in enumerate(selected) if name in cat_names]
