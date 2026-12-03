
import argparse
import json
from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from eval_baseline import CONDITIONS, Descriptor, Images, recall


@torch.no_grad()
def feature_maps(model, paths, size, bs, workers, device):
    """Backbone feature maps (N, C, h, w), kept on CPU in fp16 to save memory."""
    loader = DataLoader(Images(paths, size), batch_size=bs, num_workers=workers)
    out = []
    for x in loader:
        out.append(model.backbone(x.to(device)).half().cpu())
    return torch.cat(out)


def load_cell_fraction(mask_path, hw):
    """Fraction of each feature-map cell covered by dynamic pixels, shape (h, w)."""
    m = np.array(Image.open(mask_path).convert("L")) > 127
    m = torch.from_numpy(m).float()[None, None]
    return F.adaptive_avg_pool2d(m, hw)[0, 0]


def masked_gem(fmap, p, weights, eps=1e-6):
    """fmap (B,C,h,w); weights (B,h,w) in [0,1]. Falls back to all cells if everything is masked."""
    w = weights.flatten(1)                                  # (B, hw)
    empty = w.sum(1) < 1e-6
    w = torch.where(empty[:, None], torch.ones_like(w), w)
    x = fmap.float().clamp(min=eps).pow(p).flatten(2)       # (B, C, hw)
    pooled = (x * w[:, None, :]).sum(2) / w.sum(1, keepdim=True)
    return F.normalize(pooled.pow(1.0 / p), dim=1)


def describe(fmaps, p, frac, use, thr, soft, bs=64):
    """frac (N,h,w) dynamic fraction per cell; use (N,) bool = apply mask to this image."""
    outs = []
    for i in range(0, len(fmaps), bs):
        f = frac[i:i + bs]
        w = (1 - f) if soft else (f <= thr).float()
        w = torch.where(use[i:i + bs, None, None], w, torch.ones_like(w))
        outs.append(masked_gem(fmaps[i:i + bs], p, w))
    return torch.cat(outs)


def evaluate(q, r, conds):
    res = {"per_condition_gallery": {}, "global_gallery": {}}
    for c in CONDITIONS:
        idx = [i for i, x in enumerate(conds) if x == c]
        res["per_condition_gallery"][c] = recall(q[idx], r[idx])
        sim = q[idx] @ r.T
        pos = sim[torch.arange(len(idx)), torch.tensor(idx)].unsqueeze(1)
        rank = (sim > pos).sum(1)
        res["global_gallery"][c] = {k: (rank < k).float().mean().item() * 100 for k in (1, 5)}
    for v in res.values():
        v["mean"] = {k: sum(v[c][k] for c in CONDITIONS) / 4 for k in (1, 5)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="rgb_anon folder")
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--masks", required=True, help="--out folder of make_masks.py (contains masks/)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ckpt", default=None, help="optional fine-tuned checkpoint (default: ImageNet weights)")
    ap.add_argument("--thr", type=float, default=0.5, help="cell is dropped if dynamic fraction > thr")
    ap.add_argument("--soft", action="store_true", help="weight cells by (1 - fraction) instead of hard drop")
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results_masked.json")
    args = ap.parse_args()

    root, mroot = Path(args.root).expanduser(), Path(args.masks).expanduser() / "masks"
    with open(args.pairs, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    rows.sort(key=lambda r: (r["condition"], r["query"]))
    print(f"{len(rows)} pairs in split '{args.split}'")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Descriptor().to(device).eval()
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ck.get("model", ck) if isinstance(ck, dict) else ck)
        print("loaded", args.ckpt)
    p = model.pool.p.item()
    size = (args.height, args.width)

    fq = feature_maps(model, [root / r["query"] for r in rows], size, args.bs, args.workers, device)
    fr = feature_maps(model, [root / r["ref"] for r in rows], size, args.bs, args.workers, device)
    hw = tuple(fq.shape[-2:])
    print("feature map", hw)

    def fracs(key):
        out = []
        for r in rows:
            mp = (mroot / r[key]).with_suffix(".png")
            if not mp.exists():
                raise SystemExit(f"missing mask {mp}  (run make_masks.py with --split {args.split} --per-condition 0)")
            out.append(load_cell_fraction(mp, hw))
        return torch.stack(out)

    cq, cr = fracs("query"), fracs("ref")
    conds = [r["condition"] for r in rows]
    n = len(rows)
    yes, no = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    not_night = torch.tensor([c != "night" for c in conds])

    variants = {
        "none": (no, no),
        "both": (yes, yes),
        "query_only": (yes, no),
        "ref_only": (no, yes),
        "both_no_night": (not_night, not_night),
    }
    results = {}
    for name, (uq, ur) in variants.items():
        q = describe(fq, p, cq, uq, args.thr, args.soft)
        r = describe(fr, p, cr, ur, args.thr, args.soft)
        results[name] = evaluate(q, r, conds)

    for gal in ("global_gallery", "per_condition_gallery"):
        print(f"\n== {gal}  (R@1 / R@5, %) ==")
        print(f"{'variant':14s}" + "".join(f"{c:>12s}" for c in CONDITIONS + ["mean"]))
        for name in variants:
            v = results[name][gal]
            print(f"{name:14s}" + "".join(f"{v[c][1]:6.1f}/{v[c][5]:<5.1f}" for c in CONDITIONS + ["mean"]))

    out = {"settings": {"thr": args.thr, "soft": args.soft, "ckpt": args.ckpt, "split": args.split},
           "results": {n: {g: {c: {f"R@{k}": x for k, x in d.items()} for c, d in v.items()}
                           for g, v in res.items()} for n, res in results.items()}}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
