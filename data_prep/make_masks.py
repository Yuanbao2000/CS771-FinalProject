
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

CONDITIONS = ["fog", "night", "rain", "snow"]
DYNAMIC = {"person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"}


def pick_rows(rows, split, per_condition):
    """Evenly spaced pairs per weather, so different sequences are covered."""
    out = []
    for c in CONDITIONS:
        sel = sorted((r for r in rows if r["split"] == split and r["condition"] == c),
                     key=lambda r: r["query"])
        if per_condition and per_condition < len(sel):
            idx = np.linspace(0, len(sel) - 1, per_condition).round().astype(int)
            sel = [sel[i] for i in idx]
        out += sel
    return out


@torch.no_grad()
def dynamic_mask(model, processor, img, size, dyn_ids, device, dilate):
    h, w = size
    small = img.resize((w, h), Image.BILINEAR)
    inputs = processor(images=small, do_resize=False, return_tensors="pt").to(device)
    outputs = model(**inputs)
    # Upsample to the working size only (not to 1080p) to keep CPU memory low.
    seg = processor.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0].cpu()
    mask = torch.isin(seg, torch.tensor(dyn_ids))
    if dilate > 0:
        m = mask[None, None].float()
        mask = F.max_pool2d(m, 2 * dilate + 1, stride=1, padding=dilate)[0, 0] > 0
    return small, mask.numpy()


def save_outputs(rel, small, mask, out):
    mpath = out / "masks" / rel
    mpath.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8)).save(mpath.with_suffix(".png"))

    arr = np.array(small).astype(np.float32)
    over = arr.copy()
    over[mask] = 0.5 * over[mask] + 0.5 * np.array([255, 0, 0], dtype=np.float32)
    both = np.concatenate([arr, over], axis=1).clip(0, 255).astype(np.uint8)
    parts = Path(rel).parts                      # condition/split/sequence/name
    name = f"{parts[0]}_{parts[1]}_{Path(rel).stem}.jpg"
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    Image.fromarray(both).save(out / "overlays" / name, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to rgb_anon")
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--out", required=True, help="output folder (keep it outside the git repo)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--per-condition", type=int, default=3, help="pairs per weather; 0 = all")
    ap.add_argument("--model", default="facebook/mask2former-swin-small-cityscapes-semantic")
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--dilate", type=int, default=0, help="grow the mask by this many pixels")
    args = ap.parse_args()

    root, out = Path(args.root).expanduser(), Path(args.out).expanduser()
    with open(args.pairs, encoding="utf-8") as f:
        rows = pick_rows(list(csv.DictReader(f)), args.split, args.per_condition)
    print(f"{len(rows)} pairs ({len(rows) * 2} images) from split '{args.split}'")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model).to(device).eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    dyn_ids = sorted(i for i, n in id2label.items() if n.lower() in DYNAMIC)
    print("dynamic classes used:", {i: id2label[i] for i in dyn_ids})
    if len(dyn_ids) != len(DYNAMIC):
        raise SystemExit(f"expected {len(DYNAMIC)} dynamic classes, found {len(dyn_ids)}; check id2label: {id2label}")

    stats, size = [], (args.height, args.width)
    for n, r in enumerate(rows, 1):
        for role in ("query", "ref"):
            rel = r[role]
            img = Image.open(root / rel).convert("RGB")
            small, mask = dynamic_mask(model, processor, img, size, dyn_ids, device, args.dilate)
            save_outputs(rel, small, mask, out)
            stats.append({"path": rel, "condition": r["condition"], "role": role,
                          "dynamic_fraction": float(mask.mean())})
        print(f"[{n}/{len(rows)}] {r['query']}")

    with open(out / "stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "condition", "role", "dynamic_fraction"])
        w.writeheader()
        w.writerows(stats)

    agg = defaultdict(list)
    for s in stats:
        agg[(s["condition"], s["role"])].append(s["dynamic_fraction"])
    print("\nmean fraction of pixels marked dynamic")
    print(f"{'':8s} {'query':>8s} {'ref':>8s}")
    for c in CONDITIONS:
        q, rf = agg.get((c, "query")), agg.get((c, "ref"))
        if q and rf:
            print(f"{c:8s} {100 * np.mean(q):7.2f}% {100 * np.mean(rf):7.2f}%")
    print(f"\nlook at the images in {out / 'overlays'}")


if __name__ == "__main__":
    main()
