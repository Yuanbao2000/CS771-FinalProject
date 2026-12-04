import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eval_fusion import CONDITIONS


COMPARISONS = {
    "edges_without_mask": ("rgb", "rgb_canny"),
    "edges_with_mask": ("masked_rgb", "masked_rgb_canny"),
    "mask_without_edges": ("rgb", "masked_rgb"),
    "mask_with_edges": ("rgb_canny", "masked_rgb_canny"),
    "combined_vs_rgb": ("rgb", "masked_rgb_canny"),
}


def paired_changes(before, after):
    return {
        f"R@{k}": {
            "gains": int(((before > k) & (after <= k)).sum()),
            "losses": int(((before <= k) & (after > k)).sum()),
            "delta_pp": float(100 * ((after <= k).mean() - (before <= k).mean())),
        }
        for k in (1, 5)
    }


def summarize(ranks, weather, sequences, coverage):
    summary = {}
    for name, (baseline, variant) in COMPARISONS.items():
        before, after = ranks[baseline], ranks[variant]
        groups = {}
        for condition in CONDITIONS:
            indices = np.flatnonzero(weather == condition)
            ordered = indices[np.argsort(coverage[indices], kind="stable")]
            low, high = np.array_split(ordered, 2)
            groups[condition] = {
                "pairs": len(indices),
                "all": paired_changes(before[indices], after[indices]),
                "low_coverage": {
                    "pairs": len(low),
                    "median_fraction": float(np.median(coverage[low])),
                    **paired_changes(before[low], after[low]),
                },
                "high_coverage": {
                    "pairs": len(high),
                    "median_fraction": float(np.median(coverage[high])),
                    **paired_changes(before[high], after[high]),
                },
                "sequences": {
                    sequence: {
                        "pairs": int((sequences[indices] == sequence).sum()),
                        **paired_changes(before[indices[sequences[indices] == sequence]],
                                         after[indices[sequences[indices] == sequence]]),
                    }
                    for sequence in sorted(set(sequences[indices]))
                },
            }
        summary[name] = {
            "all_queries": paired_changes(before, after),
            "by_weather": groups,
            "weather_macro_delta_pp": {
                k: float(np.mean([entry["all"][k]["delta_pp"] for entry in groups.values()]))
                for k in ("R@1", "R@5")
            },
        }
    return summary


def plot_deltas(summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Fog", "Night", "Rain", "Snow", "Macro")
    colors = ("#275777", "#b96542", "#3e7e71")
    methods = (
        ("edges_without_mask", "Add edges to RGB"),
        ("mask_without_edges", "Add mask to RGB"),
        ("edges_with_mask", "Add edges to masked RGB"),
    )
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained", sharey=True)
    for axis, metric in zip(axes, ("R@1", "R@5")):
        for offset, ((name, label), color) in enumerate(zip(methods, colors), start=-1):
            data = summary[name]
            values = [data["by_weather"][c]["all"][metric]["delta_pp"] for c in CONDITIONS]
            values.append(data["weather_macro_delta_pp"][metric])
            axis.bar(x + 0.24 * offset, values, width=0.22, color=color, label=label)
        axis.axhline(0, color="#444444", linewidth=0.8)
        axis.set_xticks(x, labels)
        axis.set_title(metric)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.16)
    axes[0].set_ylabel("Change in recall (percentage points)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(out, dpi=210)
    plt.close(fig)


def select_cases(ranks, weather):
    rules = (
        ("Night: added edges recover Top-5", "rgb", "rgb_canny", 5, True, True),
        ("Night: added edges lose Top-1", "rgb", "rgb_canny", 1, False, True),
        ("Masking recovers Top-1", "rgb", "masked_rgb", 1, True, False),
        ("Masking loses Top-1", "rgb", "masked_rgb", 1, False, False),
    )
    cases = []
    for label, baseline, variant, k, gain, night_only in rules:
        before, after = ranks[baseline], ranks[variant]
        keep = ((before > k) & (after <= k)) if gain else ((before <= k) & (after > k))
        if night_only:
            keep &= weather == "night"
        candidates = np.flatnonzero(keep)
        if len(candidates):
            distance = np.abs(before[candidates] - after[candidates])
            i = int(candidates[np.argsort(distance, kind="stable")[len(candidates) // 2]])
            cases.append((label, baseline, variant, i))
    return cases


def plot_examples(cases, rows, ranks, root, masks_file, out):
    import matplotlib.pyplot as plt
    from PIL import Image

    with np.load(masks_file, allow_pickle=False) as archive:
        mask_index = {path: i for i, path in enumerate(archive["paths"])}
        masks = archive["masks"]
    fig, axes = plt.subplots(len(cases), 5, figsize=(13, 2.1 * len(cases)),
                             layout="constrained", squeeze=False)
    for axis_row, (label, before, after, i) in zip(axes, cases):
        row = rows[i]
        query = row["query"]
        cells = (
            (query, f"{label}\nQuery ({row['condition']})", False),
            (query, f"Predicted dynamic area {100 * float(row['query_mask_fraction']):.1f}%", True),
            (row["ref"], "Paired reference", False),
            (row[f"{before}_top1"], f"Before · reference rank {ranks[before][i]}", False),
            (row[f"{after}_top1"], f"After · reference rank {ranks[after][i]}", False),
        )
        for axis, (path, title, overlay) in zip(axis_row, cells):
            with Image.open(root / path) as source:
                image = source.convert("RGB")
                if overlay:
                    mask = masks[mask_index[path]]
                    pixels = np.asarray(image.resize((mask.shape[1], mask.shape[0]))).copy()
                    pixels[mask] = (0.52 * pixels[mask] + 0.48 * np.array([238, 58, 75])).astype(np.uint8)
                    image = Image.fromarray(pixels)
                image.thumbnail((420, 250))
                axis.imshow(image)
            axis.set_title(title, fontsize=8)
            axis.axis("off")
    fig.savefig(out, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analyze sample-level changes in the 2x2 ablation.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    directory = args.results
    with (directory / "query_ranks.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    weather = np.array([row["condition"] for row in rows])
    sequences = np.array([row["sequence"] for row in rows])
    coverage = np.array([max(float(row["query_mask_fraction"]), float(row["ref_mask_fraction"]))
                         for row in rows])
    methods = sorted(set(method for pair in COMPARISONS.values() for method in pair))
    by_gallery = {}
    for gallery in ("global", "per_condition"):
        ranks = {name: np.array([int(row[f"{name}_{gallery}"]) for row in rows]) for name in methods}
        by_gallery[gallery] = summarize(ranks, weather, sequences, coverage)
    global_results = by_gallery["global"]
    global_ranks = {name: np.array([int(row[f"{name}_global"]) for row in rows]) for name in methods}
    cases = select_cases(global_ranks, weather)
    selected = [
        {"case": label, "condition": rows[i]["condition"], "sequence": rows[i]["sequence"],
         "query": rows[i]["query"], "reference": rows[i]["ref"],
         "before_top1": rows[i][f"{before}_top1"], "after_top1": rows[i][f"{after}_top1"],
         "before_rank": int(global_ranks[before][i]), "after_rank": int(global_ranks[after][i])}
        for label, before, after, i in cases
    ]
    interaction = {
        gallery: {metric: comparisons["edges_with_mask"]["weather_macro_delta_pp"][metric]
                  - comparisons["edges_without_mask"]["weather_macro_delta_pp"][metric]
                  for metric in ("R@1", "R@5")}
        for gallery, comparisons in by_gallery.items()
    }
    output = {
        "coverage_definition": "Within each weather, split by the maximum predicted dynamic fraction of the query or its paired reference.",
        "comparisons": by_gallery,
        "interaction_delta_pp": interaction,
        "example_selection": "Median absolute rank change among the samples meeting each case criterion.",
        "examples": selected,
    }
    (directory / "insights.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    plot_deltas(global_results, directory / "ablation_by_weather.png")
    if args.root is not None and cases:
        plot_examples(cases, rows, global_ranks, args.root, directory / "validation_masks.npz",
                      directory / "retrieval_cases.png")


if __name__ == "__main__":
    main()
