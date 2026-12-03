
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.hub import download_url_to_file, get_dir

LAMA_URL = ("https://github.com/enesmsahin/simple-lama-inpainting/releases/download/"
            "v0.1.0/big-lama.pt")
CONDITIONS = ["fog", "night", "rain", "snow"]


def load_lama(device):
    path = os.environ.get("LAMA_MODEL")
    if not path:
        d = Path(get_dir()) / "checkpoints"
        d.mkdir(parents=True, exist_ok=True)
        path = d / "big-lama.pt"
        if not path.exists():
            sys.stderr.write(f"downloading {LAMA_URL}\n")
            download_url_to_file(LAMA_URL, str(path), None, progress=True)
    model = torch.jit.load(str(path), map_location=device).eval().to(device)
    return model


def pad8(a):
    c, h, w = a.shape
    return np.pad(a, ((0, 0), (0, (-h) % 8), (0, (-w) % 8)), mode="symmetric")


@torch.inference_mode()
def inpaint(model, img, mask, device):
    """img: PIL RGB, mask: bool array (H, W) with the same size. Returns PIL RGB."""
    w, h = img.size
    x = pad8(np.transpose(np.array(img), (2, 0, 1)).astype(np.float32) / 255)
    m = pad8(mask[None].astype(np.float32))
    x = torch.from_numpy(x)[None].to(device)
    m = (torch.from_numpy(m)[None].to(device) > 0).float()
    out = model(x, m)[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))


def dilate(mask, r):
    if r <= 0:
        return mask
    t = torch.from_numpy(mask)[None, None].float()
    return (F.max_pool2d(t, 2 * r + 1, stride=1, padding=r)[0, 0] > 0).numpy()


def select(rows, splits, limit):
    out = []
    for sp in splits:
        for c in CONDITIONS:
            sel = sorted((r for r in rows if r["split"] == sp and r["condition"] == c),
                         key=lambda r: r["query"])
            if limit and limit < len(sel):
                sel = [sel[i] for i in np.linspace(0, len(sel) - 1, limit).round().astype(int)]
            out += sel
        if limit:
            break                       # quick test: first split only
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="rgb_anon folder (original images)")
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--masks", required=True, help="--out folder of make_masks.py (contains masks/)")
    ap.add_argument("--out", required=True, help="output folder for inpainted images")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--dilate", type=int, default=7, help="grow the mask by this many pixels before inpainting")
    ap.add_argument("--limit", type=int, default=0, help="quick test: pairs per weather (0 = all)")
    ap.add_argument("--preview-every", type=int, default=100, help="save an original|inpainted preview every N images")
    args = ap.parse_args()

    root, out = Path(args.root).expanduser(), Path(args.out).expanduser()
    mroot = Path(args.masks).expanduser() / "masks"
    with open(args.pairs, encoding="utf-8") as f:
        rows = select(list(csv.DictReader(f)), args.splits, args.limit)
    rels = [r[k] for r in rows for k in ("query", "ref")]
    print(f"{len(rows)} pairs, {len(rels)} images, dilate {args.dilate}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU, this will be very slow")
    model = load_lama(device)
    (out / "previews").mkdir(parents=True, exist_ok=True)

    done = 0
    for n, rel in enumerate(rels, 1):
        dst = out / rel
        if dst.exists():
            continue
        mp = (mroot / rel).with_suffix(".png")
        if not mp.exists():
            raise SystemExit(f"missing mask {mp}")
        mask = np.array(Image.open(mp).convert("L")) > 127
        img = Image.open(root / rel).convert("RGB").resize((mask.shape[1], mask.shape[0]), Image.BILINEAR)
        res = inpaint(model, img, dilate(mask, args.dilate), device)
        dst.parent.mkdir(parents=True, exist_ok=True)
        res.save(dst, format="PNG", compress_level=1)    # same relative path/name as the original
        done += 1
        if args.limit or done % args.preview_every == 1:
            both = np.concatenate([np.array(img), np.array(res)], axis=1)
            parts = Path(rel).parts
            Image.fromarray(both).save(out / "previews" / f"{parts[0]}_{parts[1]}_{Path(rel).stem}.jpg", quality=88)
        if n % 50 == 0:
            print(f"[{n}/{len(rels)}]", flush=True)
    print(f"done: {done} new images in {out}")


if __name__ == "__main__":
    main()
