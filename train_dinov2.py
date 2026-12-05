"""Fine-tune the last DINOv2-S/14 blocks with the team's triplet loss."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from eval_baseline import CONDITIONS, extract, recall
from eval_dinov2 import DINOV2_REVISION, DinoDescriptor
from retrieval_details import describe_predictions, paired_ranks, recall_at_k
from train_triplet import PairDataset, triplet_loss

SIZE = (294, 518)


def trainable_tail(model, num_blocks):
    blocks = model.backbone.blocks
    if not 1 <= num_blocks <= len(blocks):
        raise ValueError(f"Select 1 to {len(blocks)} DINOv2 blocks")
    model.backbone.requires_grad_(False)
    for block in blocks[-num_blocks:]:
        block.requires_grad_(True)
    model.backbone.norm.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def validate(model, rows, root, bs, workers, device, with_predictions=False):
    model.eval()
    query = extract(model, [root / r["query"] for r in rows], SIZE, bs, workers, device)
    ref = extract(model, [root / r["ref"] for r in rows], SIZE, bs, workers, device)
    scores = query @ ref.T
    positives = torch.arange(len(rows))
    result = {"global_gallery": {}, "per_condition_gallery": {}}
    for condition in CONDITIONS:
        indices = [i for i, row in enumerate(rows) if row["condition"] == condition]
        result["global_gallery"][condition] = recall_at_k(
            paired_ranks(scores[indices], positives[indices])
        )
        result["per_condition_gallery"][condition] = {
            f"R@{k}": value for k, value in recall(query[indices], ref[indices]).items()
        }
    for gallery in result.values():
        gallery["mean"] = {
            k: sum(gallery[c][k] for c in CONDITIONS) / len(CONDITIONS)
            for k in ("R@1", "R@5")
        }
    predictions = describe_predictions(scores, rows, rows, positives) if with_predictions else None
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pairs", default=Path("pairs.csv"), type=Path)
    parser.add_argument("--outdir", default=Path("outputs/dinov2_triplet"), type=Path)
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--blocks", default=2, type=int)
    parser.add_argument("--bs", default=16, type=int, help="training pairs per batch")
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--lr", default=1e-5, type=float)
    parser.add_argument("--margin", default=0.2, type=float)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--resume", action="store_true",
                        help="continue a saved run in --outdir")
    args = parser.parse_args()
    if args.epochs < 1 or args.bs < 2:
        parser.error("use at least one epoch and two pairs per batch")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device == "cuda"

    with args.pairs.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r["split"] == "train"]
    val = sorted((r for r in rows if r["split"] == "val"), key=lambda r: (r["condition"], r["query"]))
    if len(train) < args.bs or {r["condition"] for r in val} != set(CONDITIONS):
        parser.error("training needs a full batch and validation needs all four conditions")
    root = args.root.expanduser()
    missing = [r[k] for r in train + val for k in ("query", "ref") if not (root / r[k]).is_file()]
    if missing:
        parser.error(f"missing {len(missing)} image paths under {root}, e.g. {missing[0]}")

    torch.manual_seed(args.seed)
    model = DinoDescriptor()
    parameters = trainable_tail(model, args.blocks)
    model.to(device)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = DataLoader(
        PairDataset(train, root, SIZE), batch_size=args.bs, shuffle=True,
        num_workers=args.workers, drop_last=True, pin_memory=use_amp,
    )
    metadata = {
        "split": "val",
        "gallery": "all validation references",
        "pairs_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
        "dinov2_revision": DINOV2_REVISION,
        "dinov2_input_hw": list(SIZE),
        "trainable_blocks": args.blocks,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "train_pairs": len(train), "val_pairs": len(val), "batch_size": args.bs,
        "lr": args.lr, "margin": args.margin, "seed": args.seed, "epochs": args.epochs,
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.outdir / "last.pt"
    temporary = args.outdir / "last.pt.tmp"
    history = []
    first_epoch = 1
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["metadata"] != metadata:
            parser.error("checkpoint settings differ from this run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["cpu_rng"])
        if use_amp:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        history = saved["history"]
        first_epoch = saved["epoch"] + 1

    print(f"{len(train)} train and {len(val)} val pairs on {device}; "
          f"{metadata['trainable_parameters']:,} trainable parameters, "
          f"starting at epoch {first_epoch}", flush=True)
    for epoch in range(first_epoch, args.epochs + 1):
        started = time.monotonic()
        model.train()
        total_loss = 0.0
        for q, r, group in loader:
            q, r, group = q.to(device), r.to(device), group.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                fq, fr = model(q), model(r)
            loss = triplet_loss(fq.float(), fr.float(), group, args.margin)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach().item()

        metrics, predictions = validate(
            model, val, root, args.bs, args.workers, device, with_predictions=epoch == args.epochs
        )
        entry = {"epoch": epoch, "loss": total_loss / len(loader),
                 "seconds": round(time.monotonic() - started, 2), "val": metrics}
        history.append(entry)
        (args.outdir / "history.json").write_text(
            json.dumps({"metadata": metadata, "history": history}, indent=2) + "\n"
        )
        if predictions is not None:
            (args.outdir / "predictions.json").write_text(json.dumps({
                "metadata": metadata, "metrics": metrics, "predictions": predictions,
            }, indent=2) + "\n")
        torch.save({
            "model": model.state_dict(), "epoch": epoch, "metadata": metadata,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if use_amp else None,
        }, temporary)
        temporary.replace(checkpoint)
        print(f"Epoch {epoch}/{args.epochs}: loss={entry['loss']:.4f}, "
              f"global mean={metrics['global_gallery']['mean']}, {entry['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
