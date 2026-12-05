"""Compare fixed Canny preprocessing with and without night-query brightening."""

import argparse
import csv
import hashlib
import json
from functools import partial
from pathlib import Path

import torch

from canny_input import canny_rgb
from eval_baseline import Descriptor, extract
from retrieval_details import describe_predictions, paired_ranks, recall_at_k


def brighten_then_canny(image, gamma):
    table = [round(255 * (i / 255) ** gamma) for i in range(256)]
    return canny_rgb(image.convert("RGB").point(table * 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pairs", default=Path("pairs.csv"), type=Path)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--gamma", default=0.6, type=float)
    parser.add_argument("--out", default=Path("outputs/night_canny.json"), type=Path)
    parser.add_argument("--bs", default=16, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    if not 0 < args.gamma < 1:
        parser.error("gamma must be between zero and one to brighten the queries")

    with args.pairs.open(newline="", encoding="utf-8-sig") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == args.split),
                      key=lambda r: (r["condition"], r["query"]))
    night = [i for i, row in enumerate(rows) if row["condition"] == "night"]
    query_rows = [rows[i] for i in night]
    root = args.root.expanduser()
    query_paths = [root / row["query"] for row in query_rows]
    reference_paths = [root / row["ref"] for row in rows]
    if not night or not all(path.is_file() for path in query_paths + reference_paths):
        parser.error("need all reference images and night query images for the chosen split")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = Descriptor().to(device).eval()
    size = (288, 512)
    ref = extract(model, reference_paths, size, args.bs, args.workers, device, canny_rgb)
    positives = torch.tensor(night)
    transforms = {
        "canny": canny_rgb,
        "brightened_query_canny": partial(brighten_then_canny, gamma=args.gamma),
    }
    metrics, predictions = {}, {}
    for name, transform in transforms.items():
        query = extract(model, query_paths, size, args.bs, args.workers, device, transform)
        scores = query @ ref.T
        metrics[name] = {
            "global_gallery": recall_at_k(paired_ranks(scores, positives)),
            "per_condition_gallery": recall_at_k(
                paired_ranks(query @ ref[night].T, torch.arange(len(night)))
            ),
        }
        predictions[name] = describe_predictions(scores, query_rows, rows, positives)
        print(name, metrics[name], flush=True)

    change = []
    for before, after in zip(predictions["canny"], predictions["brightened_query_canny"]):
        change.append({
            **{key: before[key] for key in ("query", "ref", "condition", "sequence")},
            "canny": before,
            "brightened_query_canny": after,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "metadata": {
            "split": args.split, "pairs_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
            "night_queries": len(night), "global_references": len(rows),
            "gamma": args.gamma, "canny_thresholds": [100, 200],
            "model": "frozen ImageNet-1K V1 ResNet-50 + GeM",
            "reference_preprocessing": "Canny without brightening",
        },
        "metrics": metrics,
        "predictions": change,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
