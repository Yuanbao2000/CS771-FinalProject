import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eval_fusion import CONDITIONS, EDGE_WEIGHTS, extract_descriptors, ranks_and_recall, read_pairs, sha256


def normalize(features):
    features = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Descriptors must be finite and have nonzero norm.")
    return features / norms


def concatenate(rgb, canny, weight):
    return np.concatenate((np.sqrt(1 - weight) * rgb, np.sqrt(weight) * canny), axis=1)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate weighted RGB-Canny descriptor concatenation on ACDC."
    )
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--root", type=Path, help="Root of the ACDC RGB image tree.")
    parser.add_argument("--rgb", type=Path, help="Fine-tuned RGB checkpoint.")
    parser.add_argument("--canny", type=Path, help="Fine-tuned Canny checkpoint.")
    parser.add_argument("--descriptor-cache", type=Path, help="Replay a previously saved descriptors.npz.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--canny-before-resize", action="store_true")
    args = parser.parse_args()
    if args.descriptor_cache is None and not all((args.root, args.rgb, args.canny)):
        parser.error("Supply --root, --rgb and --canny to extract descriptors, or --descriptor-cache to replay.")
    if args.descriptor_cache is not None and any((args.root, args.rgb, args.canny, args.canny_before_resize)):
        parser.error("The descriptor cache already fixes the images, weights and preprocessing.")

    train, val = (read_pairs(args.pairs, split) for split in ("train", "val"))
    queries, refs = ([row[key] for row in train + val] for key in ("query", "ref"))
    weather = np.array([row["condition"] for row in val])
    pairs_hash = sha256(args.pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.descriptor_cache is None:
        metadata = {
            "pairs_sha256": pairs_hash,
            "checkpoint_sha256": {name: sha256(path) for name, path in (("rgb", args.rgb), ("canny", args.canny))},
            "canny_before_resize": args.canny_before_resize,
            "device": args.device,
        }
        features = {}
        for name, checkpoint in (("rgb", args.rgb), ("canny", args.canny)):
            q, r = extract_descriptors(args, name, checkpoint, queries, refs)
            features[f"{name}_query"], features[f"{name}_ref"] = q.numpy(), r.numpy()
        np.savez_compressed(args.out / "descriptors.npz", metadata=json.dumps(metadata), **features)
    else:
        with np.load(args.descriptor_cache, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            if metadata["pairs_sha256"] != pairs_hash:
                raise ValueError("Descriptor cache was extracted using a different pair manifest.")
            features = {f"{name}_{view}": archive[f"{name}_{view}"]
                        for name in ("rgb", "canny") for view in ("query", "ref")}

    raw, centered = {}, {}
    for name in ("rgb", "canny"):
        q, r = (normalize(features[f"{name}_{view}"]) for view in ("query", "ref"))
        if q.shape != r.shape or len(q) != len(train) + len(val):
            raise ValueError(f"{name} descriptors do not match the manifest.")
        mean = (q[:len(train)].mean(axis=0) + r[:len(train)].mean(axis=0)) / 2
        raw[name] = (q[len(train):], r[len(train):])
        centered[name] = tuple(normalize(view - mean) for view in raw[name])

    weight = EDGE_WEIGHTS["fusion_20"]
    descriptors = {
        "rgb": raw["rgb"],
        "canny": raw["canny"],
        "rgb_centered": centered["rgb"],
        "canny_centered": centered["canny"],
        "concat": tuple(concatenate(rgb, canny, weight) for rgb, canny in zip(raw["rgb"], raw["canny"])),
        "concat_canny_centered": tuple(concatenate(rgb, canny, weight)
                                       for rgb, canny in zip(raw["rgb"], centered["canny"])),
        "concat_both_centered": tuple(concatenate(rgb, canny, weight)
                                      for rgb, canny in zip(centered["rgb"], centered["canny"])),
    }
    scores = {name: q @ r.T for name, (q, r) in descriptors.items()}
    score_fusion = (1 - weight) * scores["rgb"] + weight * scores["canny"]
    concat_error = float(np.max(np.abs(scores["concat"] - score_fusion)))
    if concat_error > 1e-10:
        raise ValueError("Concatenation and score fusion differ beyond floating-point tolerance.")

    ranks, metrics = {}, {}
    for name, matrix in scores.items():
        ranks[name], metrics[name] = ranks_and_recall(matrix, weather)
        print(name, metrics[name]["global"]["mean"], flush=True)
    score_ranks, _ = ranks_and_recall(score_fusion, weather)
    rank_changes = {gallery: int(np.count_nonzero(ranks["concat"][gallery] != reference))
                    for gallery, reference in score_ranks.items()}
    top1_changes = {}
    for name, galleries in ranks.items():
        top1_changes[name] = {}
        for gallery, values in galleries.items():
            rgb_hit = ranks["rgb"][gallery] == 1
            gains, losses = (~rgb_hit) & (values == 1), rgb_hit & (values > 1)
            top1_changes[name][gallery] = {
                condition: {"gains": int(gains[weather == condition].sum()),
                            "losses": int(losses[weather == condition].sum())}
                for condition in CONDITIONS
            }
    report = {
        **metadata,
        "train_pairs_for_centering": len(train),
        "validation_pairs": len(val),
        "canny_weight": weight,
        "main_method": "concat_canny_centered",
        "concat_vs_score_fusion_max_abs_error": concat_error,
        "concat_vs_score_fusion_rank_changes": rank_changes,
        "metrics": metrics,
        "top1_changes_vs_rgb": top1_changes,
    }
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.out / "query_ranks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = {f"{name}_{gallery}_rank": values for name, galleries in ranks.items()
                   for gallery, values in galleries.items()}
        writer.writerow(["condition", "query", "ref", *columns])
        for i, row in enumerate(val):
            writer.writerow([row["condition"], row["query"], row["ref"],
                             *(values[i] for values in columns.values())])


if __name__ == "__main__":
    main()
