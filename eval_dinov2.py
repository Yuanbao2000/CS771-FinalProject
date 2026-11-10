import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_baseline import CONDITIONS
from train_triplet import evaluate


DINOV2_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


class DinoDescriptor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.hub.load(
            f"facebookresearch/dinov2:{DINOV2_REVISION}", "dinov2_vits14",
            pretrained=True, trust_repo=True,
        )
        self.backbone.requires_grad_(False)

    def forward(self, x):
        return F.normalize(self.backbone.forward_features(x)["x_norm_clstoken"], dim=1)


def main():
    ap = argparse.ArgumentParser(description="Evaluate frozen DINOv2-S/14 for image retrieval.")
    ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--split", default="val")
    ap.add_argument("--height", type=int, default=294)
    ap.add_argument("--width", type=int, default=518)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results_dinov2_rgb.json")
    args = ap.parse_args()
    if args.height % 14 or args.width % 14:
        ap.error("height and width must be divisible by DINOv2's patch size (14)")

    root = Path(args.root).expanduser()
    pair_path = Path(args.pairs)
    with pair_path.open(encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == args.split]
    counts = {c: sum(row["condition"] == c for row in rows) for c in CONDITIONS}
    if not rows or not all(counts.values()):
        raise ValueError(f"Expected at least one pair per condition; got {counts}")
    missing = [str(root / row[key]) for row in rows for key in ("query", "ref")
               if not (root / row[key]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image paths missing; examples: {missing[:3]}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(rows)} {args.split} pairs, counts={counts}, device={device}", flush=True)
    model = DinoDescriptor().to(device).eval()
    weights_path = Path(torch.hub.get_dir()) / "checkpoints" / "dinov2_vits14_pretrain.pth"
    results = evaluate(model, rows, root, (args.height, args.width), args.bs, args.workers, device)
    report = {
        "metadata": {
            "model": "dinov2_vits14", "descriptor": "L2-normalized CLS token",
            "frozen": True, "dinov2_revision": DINOV2_REVISION,
            "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
            "image_size_hw": [args.height, args.width], "split": args.split,
            "pair_csv_sha256": hashlib.sha256(pair_path.read_bytes()).hexdigest(),
            "pair_count": len(rows), "condition_counts": counts,
            "torch_version": torch.__version__, "device": device,
            "metric": "team evaluate(): paired-index recall; macro-average across conditions",
        },
        "results": {name: {c: {f"R@{k}": v for k, v in vals.items()}
                            for c, vals in gallery.items()}
                    for name, gallery in results.items()},
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
