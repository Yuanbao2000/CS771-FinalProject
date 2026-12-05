import argparse
import csv
import hashlib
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

from eval_baseline import CONDITIONS, Descriptor, extract

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class PairDataset(Dataset):
    def __init__(self, rows, root, size, input_transform=None, path_transform=None):
        self.rows, self.root = rows, root
        self.path_transform = path_transform
        keys = sorted({(r["condition"], r["sequence"]) for r in rows})
        self.gid = {k: i for i, k in enumerate(keys)}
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
        q = self.read(self.root / r["query"])
        p = self.read(self.root / r["ref"])
        return q, p, self.gid[(r["condition"], r["sequence"])]

    def read(self, path):
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.path_transform is not None:
            return self.path_transform(image, path)
        return self.tf(image)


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


@torch.no_grad()
def evaluate(model, rows, root, size, bs, workers, device, input_transform=None,
             path_transform=None, rank_out=None):
    model.eval()
    rows = sorted(rows, key=lambda r: (r["condition"], r["query"]))
    q = extract(model, [root / r["query"] for r in rows], size, bs, workers, device,
                input_transform, path_transform=path_transform)
    r = extract(model, [root / r["ref"] for r in rows], size, bs, workers, device,
                input_transform, path_transform=path_transform)
    conds = [x["condition"] for x in rows]
    out = {"per_condition_gallery": {}, "global_gallery": {}}
    ranks = []
    for c in CONDITIONS:
        idx = [i for i, x in enumerate(conds) if x == c]
        condition_sim = q[idx] @ r[idx].T
        condition_rank = (condition_sim > condition_sim.diag()[:, None]).sum(1)
        out["per_condition_gallery"][c] = {
            k: (condition_rank < k).float().mean().item() * 100 for k in (1, 5)
        }
        sim = q[idx] @ r.T
        pos = sim[torch.arange(len(idx)), torch.tensor(idx)].unsqueeze(1)
        rank = (sim > pos).sum(1)
        out["global_gallery"][c] = {k: (rank < k).float().mean().item() * 100 for k in (1, 5)}
        if rank_out is not None:
            ranks.extend((rows[i], int(g) + 1, int(p) + 1)
                         for i, g, p in zip(idx, rank, condition_rank))
    for vals in out.values():
        vals["mean"] = {k: sum(vals[c][k] for c in CONDITIONS) / 4 for k in (1, 5)}
    if rank_out is not None:
        with rank_out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["condition", "sequence", "query", "ref", "global_rank", "per_condition_rank"])
            writer.writerows((r["condition"], r["sequence"], r["query"], r["ref"], g, p)
                             for r, g, p in ranks)
    return out


def show(res):
    for name, vals in res.items():
        print(f"  [{name}]  " + "  ".join(
            f"{c}: {vals[c][1]:.1f}/{vals[c][5]:.1f}" for c in CONDITIONS + ["mean"]))


def set_train(model):
    model.train()
    for m in model.modules():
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
    ap.add_argument("--input", choices=("rgb", "canny", "hed", "rgb_canny", "rgb_hed"), default="rgb")
    ap.add_argument("--canny-low", type=int, default=100)
    ap.add_argument("--canny-high", type=int, default=200)
    ap.add_argument("--out", help="default: results_triplet_<input>.json")
    ap.add_argument("--ckpt", help="default: checkpoints/<input>_triplet.pt")
    ap.add_argument("--resume-state", type=Path, help="Save and resume after completed epochs.")
    ap.add_argument("--edge-root", type=Path)
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--eval-checkpoint", type=Path)
    ap.add_argument("--rank-out", type=Path)
    args = ap.parse_args()

    input_transform = None
    if args.input == "canny" and args.edge_root is None:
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
    missing = next(
        (root / row[key] for row in train_rows + val_rows for key in ("query", "ref")
         if not (root / row[key]).is_file()),
        None,
    )
    if missing is not None:
        ap.error(f"Missing ACDC image required by the pair manifest: {missing}")
    print(f"train pairs: {len(train_rows)}, val pairs: {len(val_rows)}, device: {device}")

    path_train = path_val = None
    if args.input in ("hed", "rgb_hed", "rgb_canny") and args.edge_root is None:
        ap.error("--edge-root is required for this input mode.")
    if args.edge_root is not None:
        from edge_inputs import EdgeInput

        if args.input == "rgb":
            ap.error("--edge-root is for edge inputs only.")
        metadata_file = args.edge_root / "metadata.json"
        metadata = json.loads(metadata_file.read_text())
        paired_sha = hashlib.sha256(Path(args.pairs).read_bytes()).hexdigest()
        detector = args.input.removeprefix("rgb_")
        if metadata["pairs_sha256"] != paired_sha or metadata["detector"] != detector:
            ap.error("The edge cache has a different pair manifest or detector.")
        missing = next((args.edge_root / row[key] for row in train_rows + val_rows
                        for key in ("query", "ref") if not (args.edge_root / row[key]).is_file()), None)
        if missing is not None:
            ap.error(f"Missing edge map: {missing}")
        path_train = EdgeInput(args.input, root, size, MEAN, STD, training=True,
                               edge_root=args.edge_root)
        path_val = EdgeInput(args.input, root, size, MEAN, STD, training=False,
                             edge_root=args.edge_root)

    if args.eval_checkpoint is not None and not args.evaluate_only:
        ap.error("--eval-checkpoint requires --evaluate-only.")
    if args.rank_out is not None and not args.evaluate_only:
        ap.error("--rank-out requires --evaluate-only.")
    model = Descriptor(weights=None) if args.eval_checkpoint is not None else Descriptor()
    if args.input in ("rgb_canny", "rgb_hed"):
        from edge_inputs import add_edge_channel

        model = add_edge_channel(model)
    if args.eval_checkpoint is not None:
        model.load_state_dict(torch.load(args.eval_checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device)
    if args.evaluate_only:
        res = evaluate(model, val_rows, root, size, args.bs, args.workers, device,
                       input_transform, path_val, args.rank_out)
        show(res)
        Path(out_path).write_text(json.dumps(res, indent=2) + "\n")
        return

    dataset = PairDataset(train_rows, root, size, input_transform, path_train)
    loader = DataLoader(dataset, batch_size=args.bs, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=True)

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.pool.parameters(), "lr": args.pool_lr, "weight_decay": 0.0},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    resume_path = args.resume_state
    signature = None
    if resume_path is not None:
        options = ("input", "seed", "bs", "workers", "lr", "pool_lr", "margin",
                   "height", "width", "canny_low", "canny_high")
        signature = {key: getattr(args, key) for key in options}
        with open(args.pairs, "rb") as file:
            signature["pairs_sha256"] = hashlib.sha256(file.read()).hexdigest()
        signature.update(device=device, torch_version=str(torch.__version__))
        if args.edge_root is not None:
            signature["edge_metadata_sha256"] = hashlib.sha256(metadata_file.read_bytes()).hexdigest()
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        if resume_path.exists():
            saved = torch.load(resume_path, map_location="cpu", weights_only=True)
            if saved["signature"] != signature:
                ap.error("Resume state does not match this training configuration.")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            history = saved["history"]
            if len(history) > args.epochs:
                ap.error("Requested fewer epochs than the saved training state contains.")
            random.setstate(saved["python_rng"])
            torch.set_rng_state(saved["torch_rng"])
            if use_amp:
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
            print(f"Resuming after epoch {len(history)}", flush=True)

    for epoch in range(len(history) + 1, args.epochs + 1):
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
        res = evaluate(model, val_rows, root, size, args.bs, args.workers, device,
                       input_transform, path_val)
        print(f"epoch {epoch:2d}  loss {total / max(n, 1):.4f}  "
              f"GeM p {model.pool.p.item():.2f}  ({time.time() - t0:.0f}s)")
        show(res)
        history.append({"epoch": epoch, "loss": total / max(n, 1), "val": res})
        if resume_path is not None:
            temporary = resume_path.with_name(f"{resume_path.name}.tmp")
            torch.save({
                "signature": signature,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if use_amp else [],
            }, temporary)
            temporary.replace(resume_path)

    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved last-epoch checkpoint to {ckpt_path} and history to {out_path}")


if __name__ == "__main__":
    main()
