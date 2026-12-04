"""RGB baseline: ImageNet-pretrained ResNet-50 + GeM, no fine-tuning.

For every adverse-weather query, rank the reference (normal-weather) images
by cosine similarity and report Recall@1 / Recall@5. The correct answer for
query i is its own paired reference image i.

Usage:
    python3 eval_baseline.py --root ~/data/rgb_anon --pairs pairs.csv --split val

Two galleries are reported:
  per-condition : refs of the same weather only (e.g. fog queries vs fog refs)
  global        : refs of all four weathers pooled together (harder)
"""
import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CONDITIONS = ["fog", "night", "rain", "snow"]


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        x = x.clamp(min=self.eps).pow(self.p)
        return F.avg_pool2d(x, x.shape[-2:]).pow(1.0 / self.p).flatten(1)


class Descriptor(nn.Module):
    def __init__(self, weights=models.ResNet50_Weights.IMAGENET1K_V1):
        super().__init__()
        r = models.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(r.children())[:-2])
        self.pool = GeM()

    def forward(self, x):
        return F.normalize(self.pool(self.backbone(x)), dim=1)


class Images(Dataset):
    def __init__(self, paths, size, input_transform=None, transform_before_resize=False):
        self.paths = paths
        resize = transforms.Resize(size)
        image_steps = [resize]
        if input_transform is not None:
            image_steps = ([input_transform, resize] if transform_before_resize
                           else [resize, input_transform])
        self.tf = transforms.Compose([
            *image_steps,
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def extract(model, paths, size, bs, workers, device, input_transform=None,
            *, transform_before_resize=False):
    dataset = Images(paths, size, input_transform, transform_before_resize)
    loader = DataLoader(dataset, batch_size=bs, num_workers=workers)
    feats = []
    for x in loader:
        feats.append(model(x.to(device)).cpu())
    return torch.cat(feats)


def recall(q, r, ks=(1, 5)):
    """q[i] and r[i] are a true pair. Returns {k: recall in %}."""
    sim = q @ r.T
    pos = sim.diag().unsqueeze(1)
    rank = (sim > pos).sum(1)  # number of refs scoring strictly higher
    return {k: (rank < k).float().mean().item() * 100 for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--split", default="val")
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results_baseline_rgb.json")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    with open(args.pairs, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    rows.sort(key=lambda r: (r["condition"], r["query"]))
    print(f"{len(rows)} pairs in split '{args.split}'")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Descriptor().to(device).eval()
    size = (args.height, args.width)

    q = extract(model, [root / r["query"] for r in rows], size, args.bs, args.workers, device)
    r = extract(model, [root / r["ref"] for r in rows], size, args.bs, args.workers, device)
    conds = [row["condition"] for row in rows]

    results = {"per_condition_gallery": {}, "global_gallery": {}}

    for c in CONDITIONS:
        idx = [i for i, x in enumerate(conds) if x == c]
        results["per_condition_gallery"][c] = recall(q[idx], r[idx])

        # global gallery: this condition's queries against ALL refs
        sim = q[idx] @ r.T
        pos = sim[torch.arange(len(idx)), torch.tensor(idx)].unsqueeze(1)
        rank = (sim > pos).sum(1)
        results["global_gallery"][c] = {k: (rank < k).float().mean().item() * 100 for k in (1, 5)}

    for name in results:
        vals = results[name]
        vals["mean"] = {k: sum(vals[c][k] for c in CONDITIONS) / 4 for k in (1, 5)}

    for name, vals in results.items():
        print(f"\n== {name} ==")
        print(f"{'':8s} {'R@1':>7s} {'R@5':>7s}")
        for c in CONDITIONS + ["mean"]:
            print(f"{c:8s} {vals[c][1]:7.1f} {vals[c][5]:7.1f}")

    # JSON keys must be strings
    out = {n: {c: {f"R@{k}": v for k, v in d.items()} for c, d in vals.items()}
           for n, vals in results.items()}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
