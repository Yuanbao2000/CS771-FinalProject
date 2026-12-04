import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


CONDITIONS = ("fog", "night", "rain", "snow")
EDGE_WEIGHTS = {"rgb": 0.0, "fusion_10": 0.1, "fusion_20": 0.2,
                "fusion_30": 0.3, "canny": 1.0}


def read_pairs(path, split="val"):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split]
    rows.sort(key=lambda row: (row["condition"], row["query"]))
    if set(row["condition"] for row in rows) != set(CONDITIONS):
        raise ValueError(f"The {split} split must cover all four weather conditions.")
    for key in ("query", "ref"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"The {split} split must have unique {key} paths.")
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aligned_scores(source, queries, refs):
    with np.load(source, allow_pickle=False) as archive:
        query_paths = archive["query_paths"].tolist()
        ref_paths = archive["ref_paths"].tolist()
        scores = archive["scores"]
    if scores.shape != (len(query_paths), len(ref_paths)):
        raise ValueError(f"{source}: score matrix shape disagrees with its paths.")
    orders = []
    for actual, expected in ((query_paths, queries), (ref_paths, refs)):
        index = {path: i for i, path in enumerate(actual)}
        if len(actual) != len(index) or set(index) != set(expected):
            raise ValueError(f"{source}: paths must match the manifest without duplicates.")
        orders.append([index[path] for path in expected])
    return scores[np.ix_(*orders)]


def extract_descriptors(args, stream, source, queries, refs):
    import time

    import torch

    from eval_baseline import Descriptor, extract

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.root is None:
        raise ValueError("--root is required when extracting descriptors.")
    query_files = [args.root / path for path in queries]
    ref_files = [args.root / path for path in refs]
    missing = next((path for path in query_files + ref_files if not path.is_file()), None)
    if missing is not None:
        raise FileNotFoundError(missing)

    model = Descriptor() if source is None else Descriptor(weights=None)
    if source is not None:
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    options = {}
    if stream == "canny":
        from canny_input import canny_rgb

        options["input_transform"] = canny_rgb
        if args.canny_before_resize:
            options["transform_before_resize"] = True
    print(f"Extracting {stream} descriptors on {device}", flush=True)
    start = time.monotonic()
    settings = (288, 512), args.batch_size, args.workers, device
    q = extract(model, query_files, *settings, **options)
    r = extract(model, ref_files, *settings, **options)
    print(f"Extracted {stream} descriptors in {time.monotonic() - start:.1f}s", flush=True)
    return q, r


def extract_scores(args, stream, source, queries, refs):
    q, r = extract_descriptors(args, stream, source, queries, refs)
    return (q @ r.T).numpy()


def ranks_and_recall(scores, weather):
    all_ranks = {}
    metrics = {}
    for gallery in ("global", "per_condition"):
        ranks = np.empty(len(weather), dtype=int)
        summary = {}
        for condition in CONDITIONS:
            indices = np.flatnonzero(weather == condition)
            candidate_scores = scores[indices]
            if gallery == "per_condition":
                candidate_scores = candidate_scores[:, indices]
            ranks[indices] = 1 + (candidate_scores > scores[indices, indices, None]).sum(1)
            summary[condition] = {
                f"R@{k}": float(100 * (ranks[indices] <= k).mean()) for k in (1, 5)
            }
        summary["mean"] = {
            key: float(np.mean([summary[condition][key] for condition in CONDITIONS]))
            for key in ("R@1", "R@5")
        }
        all_ranks[gallery] = ranks
        metrics[gallery] = summary
    return all_ranks, metrics


def standardized_score_diagnostic(scores, weather, rgb_ranks):
    standardized = {}
    for branch, matrix in scores.items():
        values = matrix.astype(np.float64)
        spread = values.std(axis=1, keepdims=True)
        centered = values - values.mean(axis=1, keepdims=True)
        standardized[branch] = np.divide(centered, spread, out=np.zeros_like(values),
                                         where=spread > 0)
    weight = EDGE_WEIGHTS["fusion_20"]
    fused = (1 - weight) * standardized["rgb"] + weight * standardized["canny"]
    ranks, metrics = ranks_and_recall(fused, weather)
    flips = {}
    for gallery, rgb in rgb_ranks.items():
        standardized_ranks = ranks[gallery]
        flips[gallery] = {
            "gains": int(((rgb > 1) & (standardized_ranks == 1)).sum()),
            "losses": int(((rgb == 1) & (standardized_ranks > 1)).sum()),
        }
    return {
        "method": "Per-query z-score over all global gallery candidates",
        "edge_weight": weight,
        "exploratory": True,
        "metrics": metrics,
        "top1_changes": flips,
    }


def endpoint_comparison(metrics, path):
    with path.open(encoding="utf-8") as stream:
        expected = json.load(stream)
    if isinstance(expected, list):
        expected = next(row["val"] for row in expected if row["epoch"] == 15)
    delta = {}
    for gallery, conditions in metrics.items():
        reference = expected[f"{gallery}_gallery"]
        delta[gallery] = {}
        for condition, recalls in conditions.items():
            stats = reference[condition]
            delta[gallery][condition] = {
                key: value - stats[key if key in stats else key[2:]]
                for key, value in recalls.items()
            }
    return delta


def query_diagnostics(ranks, scores, weather):
    rgb_ranks = ranks["rgb"]["global"]
    canny_ranks = ranks["canny"]["global"]
    fused_ranks = ranks["fusion_20"]["global"]
    report = {}
    for condition in CONDITIONS:
        keep = weather == condition
        rgb_misses = keep & (rgb_ranks > 1)
        report[condition] = {
            "rgb_top1_misses": int(rgb_misses.sum()),
            "canny_top1_hits_among_rgb_misses": int((rgb_misses & (canny_ranks == 1)).sum()),
            "canny_top5_hits_among_rgb_misses": int((rgb_misses & (canny_ranks <= 5)).sum()),
            "fusion_top1_gains": int((rgb_misses & (fused_ranks == 1)).sum()),
            "fusion_top1_losses": int((keep & (rgb_ranks == 1) & (fused_ranks > 1)).sum()),
            "median_candidate_score_std": {
                stream: float(np.median(matrix[keep].std(axis=1)))
                for stream, matrix in scores.items()
            },
        }
    return report


def save_figure(query_ranks, diagnostics, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gained = [row["fusion_top1_gains"] for row in diagnostics.values()]
    lost = [-row["fusion_top1_losses"] for row in diagnostics.values()]
    fig, (counts, examples) = plt.subplots(1, 2, figsize=(8.4, 3.0), layout="constrained")
    counts.bar(CONDITIONS, gained, color="#187d6e", label="Recovered")
    counts.bar(CONDITIONS, lost, color="#b64b39", label="Lost")
    counts.axhline(0, color="black", linewidth=0.7)
    counts.set_ylabel("Top-1 query count")
    counts.legend(frameon=False, fontsize=8)
    rgb = query_ranks["rgb"]["global"]
    fused = query_ranks["fusion_20"]["global"]
    examples.scatter(rgb, fused, s=9, alpha=0.5, color="#375989", linewidths=0)
    limit = max(rgb.max(), fused.max())
    examples.plot([1, limit], [1, limit], "--", linewidth=0.8, color="gray")
    examples.set(xscale="log", yscale="log", xlabel="RGB paired-reference rank",
                 ylabel="Fusion paired-reference rank")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_retrieval_examples(rows, scores, ranks, root, path):
    import matplotlib.pyplot as plt
    from PIL import Image

    rgb = ranks["rgb"]["global"]
    fusion = ranks["fusion_20"]["global"]
    rescued = np.flatnonzero((rgb > 1) & (fusion == 1))
    lost = np.flatnonzero((rgb == 1) & (fusion > 1))
    examples = []
    for group, title in ((rescued, "Recovered"), (lost, "Lost")):
        if len(group):
            by_change = group[np.argsort(np.abs(rgb[group] - fusion[group]), kind="stable")]
            examples.append((by_change[len(group) // 2], title))
    if not examples:
        return

    fusion_scores = 0.8 * scores["rgb"] + 0.2 * scores["canny"]
    figure, axes = plt.subplots(len(examples), 4, figsize=(9, 1.8 * len(examples)),
                                squeeze=False, layout="constrained")
    for panels, (i, title) in zip(axes, examples):
        row = rows[i]
        rgb_top = i if rgb[i] == 1 else scores["rgb"][i].argmax()
        fusion_top = i if fusion[i] == 1 else fusion_scores[i].argmax()
        views = [
            (row["query"], f"{title} · {row['condition']} query"),
            (row["ref"], "Paired reference"),
            (rows[rgb_top]["ref"], f"RGB top-1 · paired rank {rgb[i]}"),
            (rows[fusion_top]["ref"], f"Fusion top-1 · paired rank {fusion[i]}"),
        ]
        for axes_item, (image_path, label) in zip(panels, views):
            with Image.open(root / image_path) as image:
                image.thumbnail((640, 360))
                axes_item.imshow(image)
            axes_item.set_title(label, fontsize=8)
            axes_item.axis("off")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate fixed-weight score fusion of RGB and Canny ResNet-50 descriptors."
    )
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--root", type=Path, help="Root of the ACDC RGB image tree.")
    parser.add_argument("--out", type=Path, required=True)
    for stream in ("rgb", "canny"):
        parser.add_argument(f"--{stream}", type=Path,
                            help="Epoch-15 checkpoint or NPZ with scores, query_paths, ref_paths.")
        parser.add_argument(f"--{stream}-expected", type=Path, help="Published baseline JSON.")
    parser.add_argument("--frozen", action="store_true",
                        help="Use ImageNet weights for any stream without a score archive.")
    parser.add_argument("--canny-before-resize", action="store_true")
    parser.add_argument("--diagnose-standardization", action="store_true",
                        help="Also evaluate the primary weight with per-query standardized scores.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if not args.frozen and (args.rgb is None or args.canny is None):
        parser.error("Supply both stream sources, or explicitly select --frozen.")
    if args.frozen and any(p and p.suffix != ".npz" for p in (args.rgb, args.canny)):
        parser.error("--frozen accepts only cached NPZ inputs or ImageNet inference.")

    rows = read_pairs(args.pairs)
    queries, refs = ([row[key] for row in rows] for key in ("query", "ref"))
    weather = np.array([row["condition"] for row in rows])
    args.out.mkdir(parents=True, exist_ok=True)
    scores, sources = {}, {}
    for stream in ("rgb", "canny"):
        source = getattr(args, stream)
        if source is not None and source.suffix == ".npz":
            scores[stream] = aligned_scores(source, queries, refs)
        else:
            scores[stream] = extract_scores(args, stream, source, queries, refs)
        if not np.isfinite(scores[stream]).all():
            raise ValueError(f"{stream} scores must be finite.")
        sources[stream] = ({"path": str(source), "sha256": sha256(source)} if source else
                           {"weights": "ResNet50_Weights.IMAGENET1K_V1"})
        output = args.out / f"{stream}_scores.npz"
        if source is None or source.resolve() != output.resolve():
            np.savez_compressed(output, scores=scores[stream], query_paths=queries, ref_paths=refs)

    ranks, metrics = {}, {}
    for method, weight in EDGE_WEIGHTS.items():
        fusion = (1 - weight) * scores["rgb"] + weight * scores["canny"]
        ranks[method], metrics[method] = ranks_and_recall(fusion, weather)

    diagnostics = query_diagnostics(ranks, scores, weather)
    deltas = {
        stream: endpoint_comparison(metrics[stream], path)
        for stream, path in (("rgb", args.rgb_expected), ("canny", args.canny_expected))
        if path is not None
    }
    report = {
        "mode": "frozen" if args.frozen else "checkpoint_or_supplied_scores",
        "pairs_sha256": sha256(args.pairs),
        "sources": sources,
        "canny_before_resize": args.canny_before_resize,
        "main_method": "fusion_20",
        "edge_weights": EDGE_WEIGHTS,
        "metrics": metrics,
        "endpoint_delta_pp": deltas,
        "global_top1_diagnostics": diagnostics,
    }
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.diagnose_standardization:
        diagnostic = standardized_score_diagnostic(scores, weather, ranks["rgb"])
        (args.out / "diagnostic_score_standardization.json").write_text(
            json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8"
        )
    with (args.out / "query_ranks.csv").open("w", newline="", encoding="utf-8") as stream:
        rank_columns = {
            f"{method}_{gallery}_rank": values
            for method, galleries in ranks.items() for gallery, values in galleries.items()
        }
        writer = csv.writer(stream)
        writer.writerow(["condition", "query", "ref", *rank_columns])
        for i, row in enumerate(rows):
            writer.writerow([row["condition"], row["query"], row["ref"],
                             *(values[i] for values in rank_columns.values())])
    save_figure(ranks, diagnostics, args.out / "rank_changes.png")
    if args.root is not None:
        save_retrieval_examples(rows, scores, ranks, args.root,
                                args.out / "retrieval_examples.png")
    for method, summaries in metrics.items():
        print(method, summaries["global"]["mean"], flush=True)
    for stream, galleries in deltas.items():
        for name, conditions in galleries.items():
            maximum = max(abs(x) for recalls in conditions.values() for x in recalls.values())
            print(f"{stream} {name}: largest endpoint difference {maximum:.3f} pp", flush=True)


if __name__ == "__main__":
    main()
