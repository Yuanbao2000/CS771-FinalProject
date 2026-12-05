import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from canny_input import canny_rgb
from eval_fusion import read_pairs, sha256


HED_WEIGHTS_SHA256 = "4b6937684bce9be1ef5163c78ec812dff9a23653bfbb451925210a64ecfaaac7"
MEAN_BGR = (104.00698793, 116.66876762, 122.67891434)
STAGES = (2, 2, 3, 3, 3)
CROP_OFFSETS = (34, 35, 36, 38, 42)


class HED(nn.Module):
    def __init__(self, proto, weights):
        super().__init__()
        net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
        self.layers = nn.ModuleDict()
        for stage, depth in enumerate(STAGES, start=1):
            for level in range(1, depth + 1):
                name = f"conv{stage}_{level}"
                self.layers[name] = self.load_layer(net, name, padding=35 if name == "conv1_1" else 1)
            name = f"score-dsn{stage}"
            self.layers[name] = self.load_layer(net, "score-dsn1-up" if stage == 1 else name)
            if stage > 1:
                step = 2 ** (stage - 1)
                name = f"upsample_{step}"
                self.layers[name] = self.load_layer(net, name, stride=step, transpose=True)
        self.layers["upscore-fuse"] = self.load_layer(net, "upscore-fuse")
        self.register_buffer("mean", torch.tensor(MEAN_BGR).view(1, 3, 1, 1))

    @staticmethod
    def load_layer(net, name, padding=0, stride=1, transpose=False):
        blobs = net.getLayer(net.getLayerId(name)).blobs
        weights = torch.from_numpy(blobs[0].copy())
        bias = torch.from_numpy(blobs[1].reshape(-1).copy()) if len(blobs) > 1 else None
        cls = nn.ConvTranspose2d if transpose else nn.Conv2d
        out_channels, in_channels, kh, kw = weights.shape
        if transpose:
            in_channels, out_channels = out_channels, in_channels
        layer = cls(in_channels, out_channels, (kh, kw), stride=stride, padding=padding,
                    bias=bias is not None)
        with torch.no_grad():
            layer.weight.copy_(weights)
            if bias is not None:
                layer.bias.copy_(bias)
        return layer

    def forward(self, rgb):
        height, width = rgb.shape[-2:]
        x = rgb[:, [2, 1, 0]].float() - self.mean
        sides = []
        for stage, (depth, off) in enumerate(zip(STAGES, CROP_OFFSETS), start=1):
            if stage > 1:
                x = F.max_pool2d(x, 2, stride=2, ceil_mode=True)
            for level in range(1, depth + 1):
                x = F.relu(self.layers[f"conv{stage}_{level}"](x))
            side = self.layers[f"score-dsn{stage}"](x)
            if stage > 1:
                side = self.layers[f"upsample_{2 ** (stage - 1)}"](side)
            sides.append(side[:, :, off:off + height, off:off + width])
        return self.layers["upscore-fuse"](torch.cat(sides, dim=1)).sigmoid()


def main():
    parser = argparse.ArgumentParser(description="Cache aligned Canny or HED maps for ACDC.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--detector", choices=("canny", "hed"), default="hed")
    parser.add_argument("--proto", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.workers <= 0:
        parser.error("--batch-size and --workers must be positive.")
    if args.detector == "hed" and (args.proto is None or args.weights is None):
        parser.error("HED requires --proto and --weights.")
    if args.detector == "hed" and sha256(args.weights) != HED_WEIGHTS_SHA256:
        parser.error("HED weights do not match the expected BSDS500 checkpoint.")
    rows = [r for split in ("train", "val") for r in read_pairs(args.pairs, split)]
    paths = list(dict.fromkeys(row[key] for row in rows for key in ("query", "ref")))
    args.out.mkdir(parents=True, exist_ok=True)
    metadata_file = args.out / "metadata.json"
    metadata = {
        "detector": args.detector, "pairs_sha256": sha256(args.pairs),
        "images": len(paths), "resolution": [288, 512],
    }
    if args.detector == "hed":
        metadata.update(weights_sha256=HED_WEIGHTS_SHA256, proto_sha256=sha256(args.proto),
                        crop_offsets=list(CROP_OFFSETS))
    else:
        metadata.update(thresholds=[100, 200], gaussian_kernel=[5, 5])
    if metadata_file.exists() and json.loads(metadata_file.read_text()) != metadata:
        raise ValueError("The edge cache uses a different manifest, model, or image size.")
    metadata_file.write_text(json.dumps(metadata, indent=2) + "\n")
    pending = [name for name in paths if not (args.out / name).is_file()]
    if not pending:
        print(f"{args.detector} cache already contains {len(paths)} images")
        return

    def load(name):
        with Image.open(args.root / name) as image:
            resized = image.convert("RGB").resize((512, 288), Image.Resampling.BILINEAR)
        if args.detector == "canny":
            return np.asarray(canny_rgb(resized).convert("L"))
        return np.asarray(resized)

    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    model = HED(args.proto, args.weights).eval().to(device) if args.detector == "hed" else None
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as workers, torch.inference_mode():
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            arrays = np.stack(list(workers.map(load, batch)))
            if model is not None:
                rgb = torch.from_numpy(arrays).permute(0, 3, 1, 2)
                maps = model(rgb.to(device))
                if maps.shape[1:] != (1, 288, 512) or not torch.isfinite(maps).all():
                    raise ValueError("Unexpected HED output.")
                arrays = maps[:, 0].mul(255).round().to(torch.uint8).cpu().numpy()
            for name, image in zip(batch, arrays):
                target = args.out / name
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".part")
                Image.fromarray(image).save(temporary, format="PNG", compress_level=1)
                temporary.replace(target)
            if start % (50 * args.batch_size) == 0 or start + args.batch_size >= len(pending):
                print(f"{args.detector} {min(start + args.batch_size, len(pending))}/{len(pending)}",
                      flush=True)


if __name__ == "__main__":
    main()
