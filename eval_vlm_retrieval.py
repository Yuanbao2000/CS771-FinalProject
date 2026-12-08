import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


WEATHER = ("fog", "night", "rain", "snow")
GALLERIES = ("global_gallery", "per_condition_gallery")
MODELS = {
    "clip": ("openai/clip-vit-base-patch16", "57c216476eefef5ab752ec549e440a49ae4ae5f3"),
    "siglip2": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_validation(pairs):
    with pairs.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    return sorted(rows, key=lambda row: (row["condition"], row["query"]))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def weather_metrics(rows, metric):
    result = {}
    for weather in WEATHER:
        group = [row for row in rows if row["condition"] == weather]
        result[weather] = metric(group)
    result["mean"] = {
        key: sum(result[weather][key] for weather in WEATHER) / len(WEATHER)
        for key in result[WEATHER[0]]
    }
    return result


def load_rgb(path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def extract_features(model, processor, names, root, batch_size, workers, device):
    import torch
    import torch.nn.functional as F

    chunks = []
    with ThreadPoolExecutor(max_workers=workers) as pool, torch.inference_mode():
        for start in range(0, len(names), batch_size):
            batch = names[start:start + batch_size]
            images = list(pool.map(load_rgb, (root / name for name in batch)))
            pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
            features = model.get_image_features(pixel_values=pixels)
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            if not torch.isfinite(features).all():
                raise ValueError("Image encoder produced a non-finite feature.")
            chunks.append(F.normalize(features.float(), dim=-1).cpu())
            print(f"Encoded {start + len(batch)}/{len(names)} images", flush=True)
    return dict(zip(names, torch.cat(chunks)))


def rank_pairs(rows, features):
    import torch

    query = torch.stack([features[row["query"]] for row in rows])
    reference = torch.stack([features[row["ref"]] for row in rows])
    all_scores = query @ reference.T
    exact_scores = all_scores.diagonal().unsqueeze(1)
    masks = torch.tensor([[a["condition"] == b["condition"] for b in rows] for a in rows])
    higher = all_scores > exact_scores
    global_ranks = higher.sum(1) + 1
    per_condition_ranks = (higher & masks).sum(1) + 1
    return [
        {**{key: row[key] for key in ("condition", "sequence", "query", "ref")},
         "global_rank": int(global_rank), "per_condition_rank": int(same_weather_rank)}
        for row, global_rank, same_weather_rank in zip(rows, global_ranks, per_condition_ranks)
    ]


def recall_metrics(rows, rank_field):
    return weather_metrics(
        rows, lambda group: {
            f"R@{k}": 100 * sum(row[rank_field] <= k for row in group) / len(group)
            for k in (1, 5)
        },
    )


def main():
    import torch
    import transformers
    from transformers import AutoImageProcessor, CLIPModel, SiglipModel

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.workers <= 0:
        parser.error("--batch-size and --workers must be positive.")
    device = torch.device(args.device)
    rows = read_validation(args.pairs)
    names = list(dict.fromkeys(row[side] for side in ("query", "ref") for row in rows))
    repo, revision = MODELS[args.model]
    cls = CLIPModel if args.model == "clip" else SiglipModel
    processor = AutoImageProcessor.from_pretrained(repo, revision=revision, use_fast=False)
    model = cls.from_pretrained(repo, revision=revision).eval().to(device)
    features = extract_features(model, processor, names, args.root, args.batch_size, args.workers, device)
    ranked = rank_pairs(rows, features)
    results = {
        gallery: recall_metrics(ranked, gallery.replace("_gallery", "_rank")) for gallery in GALLERIES
    }
    write_csv(args.out / f"{args.model}_ranks.csv", ranked[0].keys(), ranked)
    write_json(args.out / f"{args.model}.json", {
        "model": repo,
        "revision": revision,
        "pairs_sha256": sha256(args.pairs),
        "query_count": len(rows),
        "unique_images_encoded": len(names),
        "preprocessing": {
            key: value for key, value in processor.to_dict().items()
            if key in ("size", "crop_size", "do_center_crop", "resample", "image_mean", "image_std")
        },
        "feature_precision": str(model.dtype),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "results": results,
    })
    print(json.dumps({gallery: results[gallery]["mean"] for gallery in GALLERIES}), flush=True)


if __name__ == "__main__":
    main()
