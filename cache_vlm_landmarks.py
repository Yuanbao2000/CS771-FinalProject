import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval_vlm_rerank import read_shortlists
from eval_vlm_retrieval import WEATHER, load_rgb, sha256, write_json


MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
IMAGE_SIZE = (640, 352)
MAX_NEW_TOKENS = 192
MIN_AREA, MAX_AREA = 0.0004, 0.25
MAX_BOXES = 4
EXCLUDED_LABELS = re.compile(
    r"\b(?:vehicles?|cars?|trucks?|buses|bus|vans?|motorcycles?|bicycles?|"
    r"cyclists?|pedestrians?|people|person|sky|trees?|vegetation)\b", re.IGNORECASE
)
FIXED_LABEL_TERMS = re.compile(r"\bbus stop\b|\bpedestrian (?:crossing|sign|light|signal)\b", re.IGNORECASE)
PROMPT = (
    "Locate up to four compact, distinctive static landmarks visible in this street image for "
    "matching the exact location across weather and illumination. Prefer building corners, "
    "distinctive facade parts, fixed signs, traffic lights, poles, lane markings, curb corners, "
    "barriers or bridge details. Box only the visible local detail. Skip things you cannot see, "
    "vehicles, people, sky, vegetation and generic expanses of road. "
    'Return only a JSON list of objects with keys "label" and "bbox_2d". '
    'Use [x_min,y_min,x_max,y_max] normalized from 0 to 1000. Return [] if there is no visible landmark.'
)


def image_names(rows):
    by_weather = {weather: [] for weather in WEATHER}
    for row in rows:
        by_weather[row["condition"]].append(row["query"])
        for item in row["top5"]:
            path = item["ref"]
            by_weather[path.split("/", 1)[0]].append(path)
    by_weather = {weather: list(dict.fromkeys(names)) for weather, names in by_weather.items()}
    return [
        by_weather[weather][index]
        for index in range(max(map(len, by_weather.values())))
        for weather in WEATHER if index < len(by_weather[weather])
    ]


def parse_landmarks(output):
    decoder = json.JSONDecoder()
    recovered = False
    for position, char in enumerate(output):
        if char != "[":
            continue
        try:
            items, _ = decoder.raw_decode(output[position:])
        except ValueError:
            continue
        if isinstance(items, list) and (not items or isinstance(items[0], dict)):
            break
    else:
        recovered = True
        items = []
        for position, char in enumerate(output):
            if char == "{":
                try:
                    item, _ = decoder.raw_decode(output[position:])
                except ValueError:
                    continue
                if isinstance(item, dict) and "label" in item and "bbox_2d" in item:
                    items.append(item)
        if not items:
            return {"status": "invalid_json", "landmarks": [], "raw": output}
    result = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        coords = item.get("bbox_2d")
        label = item.get("label")
        if (not isinstance(label, str) or not label.strip() or not isinstance(coords, list)
                or len(coords) != 4 or not all(type(v) in (float, int) and 0 <= v <= 1000 for v in coords)):
            continue
        if EXCLUDED_LABELS.search(FIXED_LABEL_TERMS.sub("", label)):
            continue
        x1, y1, x2, y2 = (value / 1000 for value in coords)
        box = (x1, y1, x2, y2)
        if x2 <= x1 or y2 <= y1 or not MIN_AREA <= (x2 - x1) * (y2 - y1) <= MAX_AREA or box in seen:
            continue
        seen.add(box)
        result.append({"label": label.strip(), "xyxy": list(box)})
        if len(result) == MAX_BOXES:
            break
    status = ("recovered_json" if recovered else "ok") if result else ("empty" if not items else "no_valid_boxes")
    return {"status": status, "landmarks": result, "raw": output}


class Grounder:
    def __init__(self, device):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        directory = snapshot_download(
            MODEL, revision=REVISION, allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors"]
        )
        dtype = torch.bfloat16
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
            dtype = torch.float16
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            directory, dtype=dtype, attn_implementation="sdpa"
        ).eval().to(device)
        self.processor = AutoProcessor.from_pretrained(directory, padding_side="left")
        self.template = self.processor.apply_chat_template([
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        ], tokenize=False, add_generation_prompt=True)

    def generate(self, images):
        import torch

        inputs = self.processor(
            images=images, text=[self.template] * len(images), do_resize=False,
            padding=True, return_tensors="pt",
        ).to(self.device)
        length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True
            )
        return self.processor.batch_decode(tokens[:, length:], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--dinov2", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reparse", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.reparse is not None:
        cache = json.loads(args.reparse.read_text())
        cache["metadata"]["parser"] = "valid boxes from complete JSON objects"
        cache["images"] = {name: parse_landmarks(item["raw"]) for name, item in cache["images"].items()}
        write_json(args.out, cache)
        return
    if args.root is None or args.dinov2 is None or args.batch_size <= 0:
        parser.error("Grounding requires --root, --dinov2, and a positive batch size.")

    import torch
    import transformers
    from PIL import Image

    names = image_names(read_shortlists(args.dinov2, args.pairs))
    device = torch.device(args.device)
    model = Grounder(device)
    metadata = {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "image_size_wh": list(IMAGE_SIZE),
        "max_new_tokens": MAX_NEW_TOKENS, "max_boxes": MAX_BOXES, "min_box_area": MIN_AREA,
        "max_box_area": MAX_AREA, "dtype": str(model.model.dtype), "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "shortlist_sha256": sha256(args.dinov2), "pairs_sha256": sha256(args.pairs),
    }
    cache = json.loads(args.out.read_text()) if args.out.exists() else {"metadata": metadata, "images": {}}
    if cache["metadata"] != metadata or set(cache["images"]) - set(names):
        raise ValueError("Grounding cache does not match this model, prompt or shortlist.")
    pending = [name for name in names if name not in cache["images"]]
    if args.limit is not None:
        pending = pending[:args.limit]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            images = list(pool.map(
                lambda name: load_rgb(args.root / name).resize(IMAGE_SIZE, Image.Resampling.BICUBIC), batch
            ))
            outputs = model.generate(images)
            cache["images"].update({name: parse_landmarks(output) for name, output in zip(batch, outputs)})
            write_json(args.out, cache)
            print(f"Grounded {len(cache['images'])}/{len(names)} images", flush=True)


if __name__ == "__main__":
    main()
