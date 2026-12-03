"""Fine-tune ResNet-50 + GeM with a triplet loss, ignoring dynamic objects while pooling.

Same recipe as train_triplet.py (same hyper-parameters, seed, loss, evaluation protocol), the only
change: GeM pools only over feature-map cells that are NOT dynamic (cars, people, ...), on both the
adverse-weather image and its normal-weather reference. Masks come from data_prep/make_masks.py and
must exist for BOTH splits (train and val):
    make_masks.py ... --split train --per-condition 0
    make_masks.py ... --split val   --per-condition 0

The mask goes through exactly the same random crop as the image, then is reduced to the 9x16 cell grid.
After every epoch the val set is evaluated twice with the same weights:
    masked    : dynamic cells ignored (how the model was trained)
    unmasked  : plain GeM (to see whether masked training also helps without masks at test time)

Usage:
    python train_triplet_masked.py --root ~/data/rgb_anon --pairs pairs.csv --masks ~/masks
Needs eval_baseline.py and eval_masked.py in the same folder.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from eval_baseline import CONDITIONS, Descriptor
from eval_masked import describe, evaluate, feature_maps, load_cell_fraction, masked_gem

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class MaskedPairDataset(Dataset):
    """Returns (query, ref, query_cell_fraction, ref_cell_fraction, group id)."""

    def __init__(self, rows, root, mask_root, size, cells):
        self.rows, self.root, self.mask_root, self.size, self.cells = rows, root, mask_root, size, cells
        keys = sorted({(r["condition"], r["sequence"]) for r in rows})
        self.gid = {k: i for i, k in enumerate(keys)}
        self.jitter = transforms.ColorJitter(0.2, 0.2, 0.2)
        self.norm = transforms.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.rows)

    def _load(self, rel):
        img = Image.open(self.root / rel).convert("RGB")
        mpath = (self.mask_root / rel).with_suffix(".png")
        mask = Image.open(mpath).convert("L")
        # same random crop for image and mask (crop box scaled to the mask's resolution)
        i, j, h, w = transforms.RandomResizedCrop.get_params(img, (0.8, 1.0), (1.6, 1.95))
        sy, sx = mask.height / img.height, mask.width / img.width
        img = TF.resized_crop(img, i, j, h, w, self.size)
        mask = TF.resized_crop(mask, int(round(i * sy)), int(round(j * sx)),
                               max(1, int(round(h * sy))), max(1, int(round(w * sx))), self.size)
        img = self.norm(TF.to_tensor(self.jitter(img)))
        m = (TF.to_tensor(mask) > 0.5).float()[None]            # (1,1,H,W)
        frac = F.adaptive_avg_pool2d(m, self.cells)[0, 0]       # (h, w) dynamic fraction per cell
        return img, frac

    def __getitem__(self, i):
        r = self.rows[i]
        q, cq = self._load(r["query"])
        p, cp = self._load(r["ref"])
        return q, p, cq, cp, self.gid[(r["condition"], r["sequence"])]


def triplet_loss(fq, fr, groups, margin):
    sim = fq @ fr.T
    pos = sim.diag()
    same = groups[:, None] == groups[None, :]

    def one_direction(s):
        hard = s.masked_fill(same, -2.0).max(1).values
        valid = hard > -2.0
        if not valid.any():
            return s.sum() * 0.0
        return F.relu(margin - pos + hard)[valid].mean()

    return 0.5 * (one_direction(sim) + one_direction(sim.T))


def set_train(model):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def show(tag, res):
    for name, vals in res.items():
        print(f"  [{tag} / {name}]  " + "  ".join(
            f"{c}: {vals[c][1]:.1f}/{vals[c][5]:.1f}" for c in CONDITIONS + ["mean"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--masks", required=True, help="--out folder of make_masks.py (contains masks/)")
    ap.add_argument("--thr", type=float, default=0.5, help="cell is dropped if dynamic fraction > thr")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--pool_lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_triplet_masked.json")
    ap.add_argument("--ckpt", default="checkpoints/rgb_triplet_masked.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    root, mroot = Path(args.root).expanduser(), Path(args.masks).expanduser() / "masks"
    size = (args.height, args.width)
    cells = (args.height // 32, args.width // 32)      # ResNet-50 output stride is 32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    with open(args.pairs, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = sorted((r for r in rows if r["split"] == "val"), key=lambda r: (r["condition"], r["query"]))
    print(f"train pairs: {len(train_rows)}, val pairs: {len(val_rows)}, device: {device}, cells: {cells}")

    # fail early if any mask is missing
    missing = [r[k] for r in train_rows + val_rows for k in ("query", "ref")
               if not (mroot / r[k]).with_suffix(".png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} masks missing, e.g. {missing[0]}; run make_masks.py for train and val")

    loader = DataLoader(MaskedPairDataset(train_rows, root, mroot, size, cells), batch_size=args.bs,
                        shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=True)

    # val masks (fixed, no augmentation): fraction of each cell that is dynamic
    val_cq = torch.stack([load_cell_fraction((mroot / r["query"]).with_suffix(".png"), cells) for r in val_rows])
    val_cr = torch.stack([load_cell_fraction((mroot / r["ref"]).with_suffix(".png"), cells) for r in val_rows])
    val_conds = [r["condition"] for r in val_rows]
    n_val = len(val_rows)
    yes, no = torch.ones(n_val, dtype=torch.bool), torch.zeros(n_val, dtype=torch.bool)

    model = Descriptor().to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.pool.parameters(), "lr": args.pool_lr, "weight_decay": 0.0},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def val_eval():
        model.eval()
        fq = feature_maps(model, [root / r["query"] for r in val_rows], size, args.bs, args.workers, device)
        fr = feature_maps(model, [root / r["ref"] for r in val_rows], size, args.bs, args.workers, device)
        p = model.pool.p.item()
        out = {}
        for tag, (uq, ur) in {"masked": (yes, yes), "unmasked": (no, no)}.items():
            q = describe(fq, p, val_cq, uq, args.thr, False)
            r = describe(fr, p, val_cr, ur, args.thr, False)
            out[tag] = evaluate(q, r, val_conds)
        return out

    history = []
    for epoch in range(1, args.epochs + 1):
        set_train(model)
        t0, total, n = time.time(), 0.0, 0
        for q, p, cq, cp, g in loader:
            q, p, g = q.to(device), p.to(device), g.to(device)
            wq, wp = (cq <= args.thr).float().to(device), (cp <= args.thr).float().to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                mq, mp = model.backbone(q), model.backbone(p)
            fq = masked_gem(mq.float(), model.pool.p, wq)
            fr = masked_gem(mp.float(), model.pool.p, wp)
            loss = triplet_loss(fq, fr, g, args.margin)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            n += 1
        res = val_eval()
        print(f"epoch {epoch:2d}  loss {total / max(n, 1):.4f}  "
              f"GeM p {model.pool.p.item():.2f}  ({time.time() - t0:.0f}s)")
        for tag in ("masked", "unmasked"):
            show(tag, res[tag])
        history.append({"epoch": epoch, "loss": total / max(n, 1), "val": res})

    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    with open(args.out, "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved last-epoch checkpoint to {args.ckpt} and history to {args.out}")


if __name__ == "__main__":
    main()
