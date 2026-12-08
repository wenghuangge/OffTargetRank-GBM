"""Render the paper's tables and figures from the archived metrics and PR vertices."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
METRICS = ("auprc", "auroc", "f1", "precision", "recall", "accuracy")
TABLES = {
    "4": "DeepCRISPR — full test set",
    "5": "SITE-seq — full test set",
    "6": "CIRCLE-seq — full test set",
    "S1": "CIRCLE-seq — 23 nt gap-free subset",
}
SOURCES = {
    "project_model": "LightGBM benchmark",
    "official_checkpoint": "Official checkpoint, re-evaluated",
    "same_split_retrained": "Retrained on the same split",
    "paper_table3": "Published Table 3",
}
ABLATION_LABELS = {
    "full": "Full representation",
    "no_summary": "Without regional/global sums",
    "no_epi": "Without epigenetic tracks",
    "no_crisot": "Without CRISOT and its sums",
    "no_guide_id": "Without guide ID",
    "epi_equal_author": "Epigenetic equality (adjacent channels)",
    "epi_equal_correct": "Epigenetic equality (matched tracks)",
    "epi_joint_state": "Epigenetic joint states",
}
COLORS = {
    "LightGBM": "#007C83", "CRISPR-IP": "#5968A6", "CRISPR-Net": "#CA7048",
    "R-CRISPR": "#855C96", "CNN_std": "#557E52", "CnnCrispr": "#8C7046",
}


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def control_table():
    contrasts = {
        (row["task"], row["left"], row["right"]): row
        for row in read_csv("control_contrasts.csv")
    }
    comparisons = [
        ("SITE-seq, Hamming distance ≤ 6", "With sums / without sums",
         ("site_hamming_le6", "sums", "no_sums")),
        ("CIRCLE-seq, CRISOT coordinates", "Alignment column / sgRNA nucleotide",
         ("circle_coordinate_lookup", "alignment_column", "guide_nucleotide")),
        ("CIRCLE-seq, sgRNA nucleotide coordinates", "With sums / without sums",
         ("circle_guide_coordinates", "sums", "no_sums")),
        ("CIRCLE-seq, training-input overlap", "Exact removal / matched random removal",
         ("circle_overlap_removal", "purge_exact", "matched_removal")),
    ]
    rows = []
    for task, groups, key in comparisons:
        row = contrasts[key]
        rows.append([
            task, groups, f"{float(row['left_score']):.4f} / {float(row['right_score']):.4f}",
            f"{float(row['delta_left_minus_right']):+.4f} "
            f"[{float(row['ci_low']):.4f}, {float(row['ci_high']):.4f}]",
        ])
    removal = contrasts["circle_overlap_removal", "purge_exact", "matched_removal"]
    original = contrasts["circle_overlap_removal", "purge_exact", "original"]["right_auprc_mean"]
    note = (
        "Mean AUPRC across three training seeds in the overlap control: "
        f"original {float(original):.4f}, exact removal {float(removal['left_auprc_mean']):.4f}, "
        f"matched random removal {float(removal['right_auprc_mean']):.4f}."
    )
    return markdown_table(
        ["Control", "Left / right", "Macro AP (left / right)", "Macro AP difference (left − right), 95% CI"], rows
    ) + "\n\n" + note


TASKS = {
    "random_site": "SITE-seq, random split", "random_circle": "CIRCLE-seq, random split",
    "site": "SITE-seq, held-out guides", "circle": "CIRCLE-seq, held-out guides",
    "transfer": "SITE-seq → GUIDE-seq",
}
MODELS = ("LightGBM", "CRISPR-Net", "R-CRISPR", "CRISPR-IP")
REPRESENTATIONS = {"position": "Positional", "global": "Positional + global", "regional": "Positional + global + regional"}
GUIDE_METRICS = ("macro_ap", "macro_recall_at_20", "macro_recall_at_50")


def mean_and_sd(row, metric):
    mean = f"{float(row[metric + '_mean']):.4f}"
    sd = row[metric + "_sd"]
    return f"{mean} ± {float(sd):.4f}" if sd else mean


def interval(delta, low, high):
    def signed(value):
        return f"{value:+.4f}".replace("-", "−") if value else "0.0000"
    return f"{signed(delta)} [{signed(low)}, {signed(high)}]"


def granularity_table():
    data = read_csv("regional_global_three_seeds.csv")
    groups = {(row["dataset"], row["configuration"]): row for row in data}
    labels = {
        "no_summary": "None", "global_only": "Sequence-wide only",
        "regional_only": "Regional only", "full": "Regional and sequence-wide",
    }
    rows = []
    for config, label in labels.items():
        cells = [label]
        for dataset in ("site", "circle"):
            for metric in ("auprc", "f1"):
                row = groups[dataset, config]
                best = max(float(groups[dataset, c][metric + "_mean"]) for c in labels)
                value = mean_and_sd(row, metric)
                cells.append(f"**{value}**" if float(row[metric + "_mean"]) == best else value)
        rows.append(cells)
    return markdown_table(["Sum features", "SITE-seq AUPRC", "SITE-seq F1", "CIRCLE-seq AUPRC", "CIRCLE-seq F1"], rows)


def ranking_table():
    rows = []
    for row in read_csv("model_macro_ap.csv"):
        scores = [float(row[model]) for model in MODELS]
        values = [f"**{v:.4f}**" if v == max(scores) else f"{v:.4f}" for v in scores]
        rows.append([TASKS[row["task"]], row["positive_guides"], *values])
    return markdown_table(["Test task", "Guides with positives", *MODELS], rows)


def threshold_table():
    rows = []
    for r in read_csv("circle_thresholds.csv"):
        rows.append([r["model"], f"{float(r['threshold']):.6f}",
                     *[f"{float(r[k]):.4f}" for k in ("precision", "recall", "f1")],
                     f"{int(r['tp']):,}", f"{int(r['fp']):,}"])
    return markdown_table(["Model", "Threshold", "Precision", "Recall", "F1", "TP", "FP"], rows)


def inference_table():
    measurements = defaultdict(dict)
    for r in read_csv("inference_times.csv"):
        key = (r["dataset"], int(r["records"]), r["model"])
        measurements[key][r["device"], r["threads"]] = float(r["median_total_s"])
    rows = []
    order = ["LightGBM", "CRISPR-IP", "CRISPR-Net", "R-CRISPR", "CRISPR-MBTF"]
    for ds, n, model in sorted(measurements, key=lambda k: (k[0], order.index(k[2]))):
        times = measurements[ds, n, model]
        dataset = {"circle": "CIRCLE-seq", "deep": "DeepCRISPR"}[ds]
        values = [f"{times[key]:.3f}" if key in times else "—"
                  for key in (("cpu", "1"), ("cpu", "4"), ("cuda", "1"))]
        rows.append([f"{dataset}, {n:,}", model, *values])
    return markdown_table(["Dataset and record count", "Model", "CPU ×1", "CPU ×4", "GPU"], rows)


def training_table():
    rows = []
    data = sorted(read_csv("training_cost.csv"), key=lambda r: (r["device"], r["model"], r["tree_threads"]))
    for r in data:
        device = "CPU ×" + r["tree_threads"] if r["device"] == "cpu" else "GPU"
        gpu = r["gpu_allocator_peak_mib"]
        rows.append([r["model"], device, r["rounds"], f"{float(r['encoding_s']):.2f}",
                     f"{float(r['fit_s']):.2f}", f"{float(r['process_peak_rss_mib']):,.1f}",
                     f"{float(gpu):,.1f}" if gpu else "—"])
    return markdown_table(["Model", "Device", "Trees or epochs", "Encoding (s)", "Fitting (s)",
                           "Peak host memory (MiB)", "Peak GPU memory (MiB)"], rows)


def validation_tables():
    data = {(r["task"], r["configuration"]): r for r in read_csv("guide_validation_summary.csv")}
    panels = []
    for task in ("site", "circle", "transfer"):
        rows = []
        for name in (*REPRESENTATIONS, *MODELS[1:]):
            row = data[task, name]
            rows.append([REPRESENTATIONS.get(name, name), *[mean_and_sd(row, k) for k in GUIDE_METRICS]])
        panels.extend([TASKS[task], markdown_table(
            ["Model or input representation", "Macro AP", "Macro Recall@20", "Macro Recall@50"], rows
        )])
    return "\n\n".join(panels)


def paired_tables(ablations):
    rows_a = []
    for r in ablations:
        if r["configuration"] != "full":
            # Archive uses variant minus full. Reverse both bounds for the paper.
            ci = interval(-float(r["macro_ap_delta_vs_full"]), -float(r["ci_high"]), -float(r["ci_low"]))
            rows_a.append([ABLATION_LABELS[r["configuration"]], ci])
    rows_b = []
    for r in read_csv("model_macro_ap_differences.csv"):
        rows_b.append([TASKS[r["task"]], r["positive_guides"],
                       interval(*[float(r[k]) for k in ("delta", "low", "high")])])
    rows_c = []
    estimates = {(r["task"], r["left"], r["right"], r["metric"]): r
                 for r in read_csv("sequence_ablation_differences.csv")}
    for task in ("site", "circle", "transfer"):
        for left, right in (("global", "position"), ("regional", "global"), ("regional", "position")):
            cells = [TASKS[task], REPRESENTATIONS[left] + " − " + REPRESENTATIONS[right]]
            for metric in GUIDE_METRICS:
                r = estimates[task, left, right, metric]
                cells.append(interval(*[float(r[k]) for k in ("delta", "low", "high")]))
            rows_c.append(cells)
    return "\n\n".join([
        "A. Full representation minus comparison configuration",
        markdown_table(["Comparison configuration", "Difference in macro AP [95% CI]"], rows_a),
        "B. LightGBM minus CRISPR-IP",
        markdown_table(["Test task", "Guides with positives", "Difference in macro AP [95% CI]"], rows_b),
        "C. Sequence-only ablations across three training seeds",
        markdown_table(["Test task", "Representations (left minus right)", "Difference in macro AP [95% CI]",
                        "Difference in macro Recall@20 [95% CI]", "Difference in macro Recall@50 [95% CI]"], rows_c),
    ])


def write_tables(output, main_rows, ablations):
    sections = ["# Archived benchmark results"]
    for table, title in TABLES.items():
        rows = [row for row in main_rows if row["table"] == table]
        comparable = [row for row in rows if row["source"] != "paper_table3"]
        best = {key: max(float(row[key]) for row in comparable) for key in METRICS}
        cells = []
        for row in rows:
            literature = row["source"] == "paper_table3"
            values = []
            for key in METRICS:
                val = float(row[key])
                text = f"{val:.3f}" if literature else f"{val:.4f}"
                values.append(f"**{text}**" if not literature and val == best[key] else text)
            cells.append([row["model"], SOURCES[row["source"]], *values])
        sections.extend([f"## Table {table}. {title}", markdown_table(
            ["Model", "Source", "AUPRC", "AUROC", "F1", "Precision", "Recall", "Accuracy"], cells
        )])
    cells = []
    for row in ablations:
        cells.append([ABLATION_LABELS[row["configuration"]]] + [
            f"{float(row[key + '_mean']):.4f} ± {float(row[key + '_sd']):.4f}"
            for key in ("auprc", "macro_ap")
        ])
    sections.extend(["## Table 7. DeepCRISPR ablation across three training seeds",
                     markdown_table(["Input representation", "AUPRC", "Macro AP"], cells)])

    sections.extend([
        "## Table 8. Regional/global ablation (three training seeds, mean ± sample SD)", granularity_table(),
        "## Table 9. Macro AP on shared test populations",
        "Random splits used the full LightGBM feature set and scored each test record. "
        "The two held-out-guide tests and the cross-assay test used sequence-only inputs "
        "and scored each distinct sequence pair once.", ranking_table(),
        "## Table 10. CIRCLE-seq thresholds (shared fitting and development data)", threshold_table(),
        "## Table 11. Encoding and inference (median seconds over three runs)", inference_table(),
        "## Table 12. SITE-seq training (one fold, 162,441 records)", training_table(),
        "## Table S4. Unseen-guide and cross-assay validation",
        "Averages give equal weight to each guide with at least one positive candidate "
        "(9 guides for SITE-seq, 10 for CIRCLE-seq and 44 for GUIDE-seq). For LightGBM, "
        "global features include pair composition and sequence-wide counts. LightGBM results "
        "are means ± sample standard deviations across three training seeds. Each sequence "
        "network was trained with one seed.", validation_tables(),
        "## Table S5. Candidate range, CRISOT coordinates and repeated inputs", control_table(),
        "## Table S6. Paired differences and 95% guide-bootstrap intervals", paired_tables(ablations),
    ])
    (output / "tables.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def plot_pr(plt, output, rows):
    curves = defaultdict(list)
    with gzip.open(DATA / "figure2_pr.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for point in csv.DictReader(handle):
            curves[point["dataset"], point["model"]].append(
                (float(point["recall"]), float(point["precision"]))
            )
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.65), layout="constrained")
    for ax, dataset, title in zip(axes, ("site", "circle"), ("A   SITE-seq", "B   CIRCLE-seq")):
        panel = [r for r in rows if r["dataset"] == dataset and r["population"] == "full"]
        for row in panel:
            model = row["model"]
            points = curves[dataset, model]
            recall, precision = zip(*points)
            # The archived vertices are in decreasing recall order, as in scikit-learn.
            area = sum((r0 - r1) * (p0 + p1) / 2
                       for (r0, p0), (r1, p1) in zip(points, points[1:]))
            if abs(area - float(row["auprc"])) > 1e-10:
                raise ValueError(f"Archived PR area does not match {dataset}/{model}")
            ax.plot(recall, precision, color=COLORS[model], label=f"{model}  {area:.3f}",
                    linewidth=2.2 if model == "LightGBM" else 1.3)
        n, positives = int(panel[0]["test_rows"]), int(panel[0]["test_positives"])
        ax.axhline(positives / n, color="#8C9399", linestyle=":", linewidth=1)
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
        ax.set_title(f"{title}\n{n:,} candidates · {positives:,} positives", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.13)
        ax.legend(loc="lower left", bbox_to_anchor=(.02, .045), fontsize=7,
                  framealpha=.95, edgecolor="#D8DEE5")
    for ext in ("pdf", "png"):
        fig.savefig(output / f"figure2_pr.{ext}", dpi=300)
    plt.close(fig)


def plot_ablation(plt, output, ablations):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.9), sharey=True, layout="constrained")
    for ax, key, title in zip(axes, ("auprc", "macro_ap"), ("A   AUPRC", "B   Macro AP")):
        reference = next(row for row in ablations if row["configuration"] == "full")
        ax.axvline(float(reference[key + "_mean"]), color="#007C83", ls="--", lw=1)
        for i, row in enumerate(ablations):
            color = {"full": "#007C83", "no_summary": "#CA7048"}.get(row["configuration"], "#6B859D")
            ax.errorbar(float(row[key + "_mean"]), i, xerr=float(row[key + "_sd"]),
                        fmt="o", color=color, capsize=3, markersize=5)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set(xlabel="Mean ± sample SD", xlim=(.73, .875), ylim=(len(ablations) - .4, -.6))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(ablations)), [ABLATION_LABELS[r["configuration"]] for r in ablations])
    for ext in ("pdf", "png"):
        fig.savefig(output / f"figure3_ablation.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE.parent / "outputs" / "paper")
    parser.add_argument("--tables-only", action="store_true", help="Write Markdown tables without Matplotlib.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv("random_split.csv")
    ablations = read_csv("deep_ablation.csv")
    write_tables(args.out_dir, rows, ablations)
    if not args.tables_only:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_pr(plt, args.out_dir, rows)
        plot_ablation(plt, args.out_dir, ablations)
    print(args.out_dir.resolve())


if __name__ == "__main__":
    main()
