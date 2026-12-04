import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eval_feature_fusion import concatenate, normalize
from eval_fusion import EDGE_WEIGHTS, ranks_and_recall, read_pairs, sha256


MODEL_ID = "facebook/mask2former-swin-small-cityscapes-semantic"
REVISION = "91281d0492f2175fc409c66a231bc2ff9c4ebaf0"
DYNAMIC = ["person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
SIZE = (288, 512)


def masked_pool(x, keep, pool):
    import torch

    weighted = x.clamp(min=pool.eps).pow(pool.p) * keep
    denominator = keep.sum(dim=(-2, -1))
    pooled = (weighted.sum(dim=(-2, -1)) / denominator.clamp(min=pool.eps)).pow(1.0 / pool.p)
    return torch.where(denominator > pool.eps, pooled, pool(x))


def checks(pool, device):
    import torch

    generator = torch.Generator(device=device).manual_seed(771)
    x = torch.rand((2, 8, 9, 16), generator=generator, device=device)
    ones = torch.ones((2, 1, 9, 16), device=device)
    zeros = torch.zeros_like(ones)
    assert torch.allclose(masked_pool(x, ones, pool), pool(x), atol=1e-6, rtol=1e-5)
    assert torch.allclose(masked_pool(x, zeros, pool), pool(x), atol=1e-6, rtol=1e-5)
    x.fill_(2)
    assert torch.allclose(masked_pool(x, ones * 0.3, pool), pool(x), atol=1e-6, rtol=1e-5)


def extract_rgb(args, paths, training_count, out):
    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import Image
    from torchvision import transforms

    from eval_baseline import Descriptor
    device = torch.device(args.device)
    model = Descriptor(weights=None)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    checks(model.pool, device)
    processor = transformers.Mask2FormerImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    segmenter = transformers.Mask2FormerForUniversalSegmentation.from_pretrained(
        MODEL_ID, revision=REVISION
    ).to(device).eval()
    labels = {name: int(key) for key, name in segmenter.config.id2label.items()}
    dynamic_ids = torch.tensor([labels[name] for name in DYNAMIC], device=device)
    resize = transforms.Resize(SIZE)
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def load_image(path):
        with Image.open(args.root / path) as image:
            return resize(image.convert("RGB"))

    result = {"rgb": [], "masked_rgb": [], "coverage": [], "fallback": []}
    validation_masks = []
    validation_paths = []
    total = len(paths)
    batch_size = args.batch_size
    with ThreadPoolExecutor(max_workers=args.workers) as workers, torch.inference_mode():
        for start in range(0, total, batch_size):
            batch = paths[start:start + batch_size]
            images = list(workers.map(load_image, batch))
            inputs = processor(images=images, return_tensors="pt").to(device)
            predictions = segmenter(**inputs)
            semantic = processor.post_process_semantic_segmentation(
                predictions, target_sizes=[SIZE] * len(batch)
            )
            dynamic = torch.isin(torch.stack(semantic).to(device), dynamic_ids).unsqueeze(1)
            feature_map = model.backbone(torch.stack([preprocess(im) for im in images]).to(device))
            keep = 1 - F.adaptive_avg_pool2d(dynamic.float(), feature_map.shape[-2:])
            result["rgb"].append(F.normalize(model.pool(feature_map), dim=1).cpu().numpy())
            result["masked_rgb"].append(
                F.normalize(masked_pool(feature_map, keep, model.pool), dim=1).cpu().numpy()
            )
            result["coverage"].append(dynamic.float().mean(dim=(1, 2, 3)).cpu().numpy())
            result["fallback"].append((keep.sum(dim=(1, 2, 3)) <= model.pool.eps).cpu().numpy())
            mask_start = max(0, training_count - start)
            if mask_start < len(batch):
                validation_masks.append(dynamic[mask_start:, 0].cpu().numpy())
                validation_paths.extend(batch[mask_start:])
            if start % (50 * batch_size) == 0 or start + batch_size >= total:
                print(f"Extracted {min(start + batch_size, total)}/{total} images", flush=True)

    np.savez_compressed(out / "validation_masks.npz",
                        paths=validation_paths, masks=np.concatenate(validation_masks))
    features = {name: np.concatenate(values) for name, values in result.items()}
    runtime = {
        "mask_model": MODEL_ID,
        "mask_model_revision": REVISION,
        "mask_classes": DYNAMIC,
        "gem_exponent": model.pool.p.item(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "batch_size": batch_size,
    }
    return features, runtime


def main():
    parser = argparse.ArgumentParser(description="Evaluate a 2x2 RGB, Canny and masked GeM ablation.")
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--canny-cache", type=Path, required=True)
    parser.add_argument("--rgb-cache", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.rgb_cache is None and (args.root is None or args.checkpoint is None):
        parser.error("Provide --root and --checkpoint to extract features, or provide --rgb-cache to replay.")
    if args.batch_size <= 0 or args.workers <= 0:
        parser.error("--batch-size and --workers must be positive.")

    train, val = (read_pairs(args.pairs, split) for split in ("train", "val"))
    train_count, val_count = len(train), len(val)
    paths = [row[key] for split in (train, val) for key in ("query", "ref") for row in split]
    weather = np.array([row["condition"] for row in val])
    pairs_hash = sha256(args.pairs)
    with np.load(args.canny_cache, allow_pickle=False) as archive:
        canny_metadata = json.loads(archive["metadata"].item())
        if canny_metadata["pairs_sha256"] != pairs_hash:
            raise ValueError("Canny cache uses a different pair manifest.")
        canny = [normalize(archive[f"canny_{view}"]) for view in ("query", "ref")]
    if any(view.shape[0] != train_count + val_count for view in canny):
        raise ValueError("Canny cache does not cover all train and validation pairs.")

    args.out.mkdir(parents=True, exist_ok=True)
    expected_rgb = canny_metadata["checkpoint_sha256"]["rgb"]
    if args.rgb_cache is None:
        if sha256(args.checkpoint) != expected_rgb:
            raise ValueError("The RGB checkpoint differs from the one paired with the Canny cache.")
        features, runtime = extract_rgb(args, paths, 2 * train_count, args.out)
        metadata = {
            "pairs_sha256": pairs_hash,
            "rgb_checkpoint_sha256": expected_rgb,
            "canny_checkpoint_sha256": canny_metadata["checkpoint_sha256"]["canny"],
            "canny_cache_sha256": sha256(args.canny_cache),
            **runtime,
        }
        np.savez_compressed(args.out / "rgb_descriptors.npz", paths=paths,
                            metadata=json.dumps(metadata), **features)
    else:
        with np.load(args.rgb_cache, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            if archive["paths"].tolist() != paths or metadata["pairs_sha256"] != pairs_hash:
                raise ValueError("RGB cache is misaligned with the pair manifest.")
            if metadata["rgb_checkpoint_sha256"] != expected_rgb:
                raise ValueError("RGB cache uses a different checkpoint.")
            if metadata["canny_cache_sha256"] != sha256(args.canny_cache):
                raise ValueError("Canny cache differs from the archive used in the original run.")
            features = {name: archive[name] for name in ("rgb", "masked_rgb", "coverage", "fallback")}

    training_images = 2 * train_count
    raw, centered = {}, {}
    for name in ("rgb", "masked_rgb"):
        vectors = normalize(features[name])
        if len(vectors) != len(paths):
            raise ValueError(f"{name} does not cover the full pair manifest.")
        raw[name] = np.split(vectors[training_images:], [val_count])
        mean = vectors[:training_images].mean(axis=0)
        centered[name] = [normalize(part - mean) for part in raw[name]]
    canny_mean = (canny[0][:train_count].mean(axis=0) + canny[1][:train_count].mean(axis=0)) / 2
    canny_val = [normalize(view[train_count:] - canny_mean) for view in canny]
    weight = EDGE_WEIGHTS["fusion_20"]
    descriptors = {
        "rgb_raw": raw["rgb"],
        "rgb": centered["rgb"],
        "rgb_canny": [concatenate(a, b, weight) for a, b in zip(centered["rgb"], canny_val)],
        "masked_rgb": centered["masked_rgb"],
        "masked_rgb_canny": [concatenate(a, b, weight)
                             for a, b in zip(centered["masked_rgb"], canny_val)],
    }
    scores = {name: q @ r.T for name, (q, r) in descriptors.items()}
    metrics, ranks = {}, {}
    for name, matrix in scores.items():
        ranks[name], metrics[name] = ranks_and_recall(matrix, weather)
        print(name, metrics[name]["global"]["mean"], flush=True)
    with (args.out / "query_ranks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        columns = {f"{name}_{gallery}": values for name, galleries in ranks.items()
                   for gallery, values in galleries.items()}
        writer.writerow(["condition", "sequence", "query", "ref", "query_mask_fraction",
                         "ref_mask_fraction", *columns, *(f"{name}_top1" for name in scores)])
        for i, row in enumerate(val):
            writer.writerow([
                row["condition"], row["sequence"], row["query"], row["ref"],
                features["coverage"][training_images + i],
                features["coverage"][training_images + val_count + i],
                *(values[i] for values in columns.values()),
                *(val[i if ranks[name]["global"][i] == 1 else matrix[i].argmax()]["ref"]
                  for name, matrix in scores.items()),
            ])
    report = {
        **metadata,
        "training_pairs_for_centering": train_count,
        "validation_pairs": val_count,
        "validation_empty_mask_fallbacks": int(features["fallback"][training_images:].sum()),
        "canny_weight": weight,
        "metrics": metrics,
    }
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
