"""Fine-tune ResNet-50 + GeM with a triplet loss on RGB or Canny edges.

Training data : split 'train' (1600 adverse/normal pairs).
Monitoring    : split 'val' (same Recall@1/@5 protocol as eval_baseline.py).

Triplets are mined inside each batch:
  anchor   = adverse-weather image
  positive = its paired normal-weather image
  negative = the most similar normal-weather image in the batch that comes from a
             DIFFERENT driving sequence (neighbouring frames of the same sequence look
             alike and must not be used as negatives).
The loss is applied in both directions (adverse->normal and normal->adverse).

Usage:
    python3 train_triplet.py --root ~/data/rgb_anon --pairs pairs.csv
    python3 train_triplet.py --root ~/data/rgb_anon --pairs pairs.csv --input canny
Needs eval_baseline.py in the same folder.
"""
import argparse
import csv
import json
import random
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from eval_baseline import CONDITIONS, Descriptor, extract, recall

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class PairDataset(Dataset):
    def __init__(self, rows, root, size, input_transform=None):
        self.rows, self.root = rows, root
        keys = sorted({(r["condition"], r["sequence"]) for r in rows})
        self.gid = {k: i for i, k in enumerate(keys)}
        # no horizontal flips: query and ref are augmented independently,
        # and a flipped query would no longer match its unflipped ref
        steps = [
            transforms.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(1.6, 1.95)),
            transforms.ColorJitter(0.2, 0.2, 0.2),
        ]
        if input_transform is not None:
            steps.append(input_transform)
        self.tf = transforms.Compose([
            *steps,
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        q = self.tf(Image.open(self.root / r["query"]).convert("RGB"))
        p = self.tf(Image.open(self.root / r["ref"]).convert("RGB"))
        return q, p, self.gid[(r["condition"], r["sequence"])]


def triplet_loss(fq, fr, groups, margin):
    sim = fq @ fr.T                               # B x B cosine similarities
    pos = sim.diag()
    same = groups[:, None] == groups[None, :]     # same sequence (includes the diagonal)

    def one_direction(s):
        hard = s.masked_fill(same, -2.0).max(1).values   # hardest valid negative
        valid = hard > -2.0
        if not valid.any():
            return s.sum() * 0.0
        return F.relu(margin - pos + hard)[valid].mean()

    return 0.5 * (one_direction(sim) + one_direction(sim.T))


@torch.no_grad()
def evaluate(model, rows, root, size, bs, workers, device, input_transform=None):
    model.eval()
    rows = sorted(rows, key=lambda r: (r["condition"], r["query"]))
    q = extract(model, [root / r["query"] for r in rows], size, bs, workers, device, input_transform)
    r = extract(model, [root / r["ref"] for r in rows], size, bs, workers, device, input_transform)
    conds = [x["condition"] for x in rows]
    out = {"per_condition_gallery": {}, "global_gallery": {}}
    for c in CONDITIONS:
        idx = [i for i, x in enumerate(conds) if x == c]
        out["per_condition_gallery"][c] = recall(q[idx], r[idx])
        sim = q[idx] @ r.T
        pos = sim[torch.arange(len(idx)), torch.tensor(idx)].unsqueeze(1)
        rank = (sim > pos).sum(1)
        out["global_gallery"][c] = {k: (rank < k).float().mean().item() * 100 for k in (1, 5)}
    for vals in out.values():
        vals["mean"] = {k: sum(vals[c][k] for c in CONDITIONS) / 4 for k in (1, 5)}
    return out


def show(res):
    for name, vals in res.items():
        print(f"  [{name}]  " + "  ".join(
            f"{c}: {vals[c][1]:.1f}/{vals[c][5]:.1f}" for c in CONDITIONS + ["mean"]))


def set_train(model):
    model.train()
    for m in model.modules():          # keep BatchNorm statistics frozen (small batches)
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5, help="backbone learning rate")
    ap.add_argument("--pool_lr", type=float, default=1e-3, help="GeM exponent learning rate")
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input", choices=("rgb", "canny"), default="rgb")
    ap.add_argument("--canny-low", type=int, default=100)
    ap.add_argument("--canny-high", type=int, default=200)
    ap.add_argument("--out", help="default: results_triplet_<input>.json")
    ap.add_argument("--ckpt", help="default: checkpoints/<input>_triplet.pt")
    args = ap.parse_args()

    input_transform = None
    if args.input == "canny":
        if not 0 <= args.canny_low < args.canny_high:
            ap.error("Canny thresholds must satisfy 0 <= --canny-low < --canny-high")
        from canny_input import canny_rgb

        input_transform = partial(
            canny_rgb, low_threshold=args.canny_low, high_threshold=args.canny_high
        )
        print(f"Canny thresholds: {args.canny_low}/{args.canny_high}", flush=True)
    out_path = args.out if args.out is not None else f"results_triplet_{args.input}.json"
    ckpt_path = args.ckpt if args.ckpt is not None else f"checkpoints/{args.input}_triplet.pt"

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = Path(args.root).expanduser()
    size = (args.height, args.width)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    with open(args.pairs, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    print(f"train pairs: {len(train_rows)}, val pairs: {len(val_rows)}, device: {device}")

    dataset = PairDataset(train_rows, root, size, input_transform)
    loader = DataLoader(dataset, batch_size=args.bs, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=True)

    model = Descriptor().to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.pool.parameters(), "lr": args.pool_lr, "weight_decay": 0.0},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    for epoch in range(1, args.epochs + 1):
        set_train(model)
        t0, total, n = time.time(), 0.0, 0
        for q, p, g in loader:
            q, p, g = q.to(device), p.to(device), g.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                fq, fr = model(q), model(p)
            loss = triplet_loss(fq.float(), fr.float(), g, args.margin)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            n += 1
        res = evaluate(model, val_rows, root, size, args.bs, args.workers, device, input_transform)
        print(f"epoch {epoch:2d}  loss {total / max(n, 1):.4f}  "
              f"GeM p {model.pool.p.item():.2f}  ({time.time() - t0:.0f}s)")
        show(res)
        history.append({"epoch": epoch, "loss": total / max(n, 1), "val": res})

    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved last-epoch checkpoint to {ckpt_path} and history to {out_path}")


if __name__ == "__main__":
    main()
