import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
import torchvision

from eval_baseline import CONDITIONS, Descriptor, extract, recall
from eval_dinov2 import DINOV2_REVISION, DinoDescriptor


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def evaluate_model(model, rows, root, size, bs, workers, device):
    model = model.to(device).eval()
    queries = extract(model, [root / r["query"] for r in rows], size, bs, workers, device)
    refs = extract(model, [root / r["ref"] for r in rows], size, bs, workers, device)
    similarities = queries @ refs.T
    positives = similarities.diag().unsqueeze(1)
    better_counts = (similarities > positives).sum(1)
    indices = torch.argsort(similarities, dim=1, descending=True, stable=True)
    predictions = []
    for i, row in enumerate(rows):
        rank = int(better_counts[i]) + 1
        ordered = indices[i].tolist()
        standard_top1 = ordered[0]
        ordered.remove(i)
        ordered.insert(rank - 1, i)
        top = [{"ref": rows[j]["ref"], "condition": rows[j]["condition"],
                "score": float(similarities[i, j])} for j in ordered[:5]]
        if (rank == 1) != (top[0]["ref"] == row["ref"]):
            raise ValueError(f"Rank and top-1 disagree for {row['query']}")
        predictions.append({"query": row["query"], "ref": row["ref"],
                            "condition": row["condition"], "sequence": row["sequence"],
                            "paired_rank": rank, "paired_score": float(positives[i]),
                            "paired_score_tie_count": int((similarities[i] == positives[i]).sum()),
                            "top1_score_tie_count": int((similarities[i] == similarities[i].max()).sum()),
                            "index_tiebreak_top1_ref": rows[standard_top1]["ref"], "top5": top})
    metrics = {"global_gallery": {}, "per_condition_gallery": {}}
    for condition in CONDITIONS:
        indices_c = [i for i, row in enumerate(rows) if row["condition"] == condition]
        local = recall(queries[indices_c], refs[indices_c])
        metrics["per_condition_gallery"][condition] = {f"R@{k}": v for k, v in local.items()}
        metrics["global_gallery"][condition] = {
            f"R@{k}": 100 * sum(predictions[i]["paired_rank"] <= k for i in indices_c) / len(indices_c)
            for k in (1, 5)
        }
    for gallery in metrics.values():
        gallery["mean"] = {f"R@{k}": sum(gallery[c][f"R@{k}"] for c in CONDITIONS) / len(CONDITIONS)
                           for k in (1, 5)}
    return predictions, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root, pair_path = Path(args.root).expanduser(), Path(args.pairs)
    with pair_path.open(newline="", encoding="utf-8") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == "val"),
                      key=lambda r: (r["condition"], r["query"]))
    if not rows or any(not (root / r[key]).is_file() for r in rows for key in ("query", "ref")):
        raise ValueError("Validation pairs are empty or image files are missing")
    if len({r["ref"] for r in rows}) != len(rows):
        raise ValueError("The reference paths are not unique")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Extracting {len(rows)} validation pairs on {device}", flush=True)
    resnet, resnet_metrics = evaluate_model(Descriptor(), rows, root, (288, 512), 32, args.workers, device)
    print("ResNet complete", flush=True)
    dinov2, dinov2_metrics = evaluate_model(DinoDescriptor(), rows, root, (294, 518), 16, args.workers, device)
    print("DINOv2 complete", flush=True)
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    output = {
        "metadata": {
            "split": "val", "count": len(rows), "gallery": "all validation references",
            "positive": "the reference paired by pairs.csv",
            "recall_tie_rule": "rank = 1 + number of strictly higher scores; positive wins score ties",
            "condition_counts": dict(Counter(r["condition"] for r in rows)),
            "pairs_sha256": sha256(pair_path), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "device": device,
            "resnet_weights_sha256": sha256(hub / "resnet50-0676ba61.pth"),
            "dinov2_weights_sha256": sha256(hub / "dinov2_vits14_pretrain.pth"),
            "dinov2_revision": DINOV2_REVISION,
            "resnet_input_hw": [288, 512], "dinov2_input_hw": [294, 518],
        },
        "metrics": {"resnet": resnet_metrics, "dinov2": dinov2_metrics},
        "predictions": [{"query": a["query"], "ref": a["ref"], "condition": a["condition"],
                         "sequence": a["sequence"],
                         "resnet": {k: a[k] for k in ("paired_rank", "paired_score", "paired_score_tie_count", "top1_score_tie_count", "index_tiebreak_top1_ref", "top5")},
                         "dinov2": {k: b[k] for k in ("paired_rank", "paired_score", "paired_score_tie_count", "top1_score_tie_count", "index_tiebreak_top1_ref", "top5")}}
                        for a, b in zip(resnet, dinov2)],
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["metrics"], indent=2), flush=True)
    print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
