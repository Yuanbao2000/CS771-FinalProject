import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval_vlm_retrieval import load_rgb, read_validation, sha256, weather_metrics, write_csv, write_json


MODEL = "Qwen/Qwen3-VL-Reranker-2B"
REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
IMAGE_SIZE = (448, 256)
SHORTLIST = 5
OBJECTIVE = "Determine whether the query and candidate images show the same physical location."
PROMPTS = {
    "generic": OBJECTIVE,
    "static_cues": OBJECTIVE + (
        " Compare stationary scene geometry and spatial arrangement, such as road layout, "
        "building outlines, and fixed signs or landmarks. Discount changes in weather, lighting, "
        "vehicles, and pedestrians. Distinguish the exact place from visually similar streets."
    ),
}
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".')


def read_shortlists(path, pairs):
    export = json.loads(path.read_text())
    if export["metadata"]["pairs_sha256"] != sha256(pairs):
        raise ValueError("DINOv2 shortlists and validation manifest have different hashes.")
    if export["metadata"]["gallery"] != "all validation references":
        raise ValueError("Expected DINOv2 shortlists from the global validation gallery.")
    expected = {
        (row["condition"], row["sequence"], row["query"], row["ref"])
        for row in read_validation(pairs)
    }
    rows = export["predictions"]
    actual = [(row["condition"], row["sequence"], row["query"], row["ref"]) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("DINOv2 export does not match every validation query and reference.")
    reference_paths = {key[-1] for key in expected}
    for row in rows:
        paths = [candidate["ref"] for candidate in row["top5"]]
        rank = next((index for index, path in enumerate(paths, 1) if path == row["ref"]), 0)
        if rank != (row["paired_rank"] if row["paired_rank"] <= SHORTLIST else 0):
            raise ValueError(f"Shortlist membership and paired rank disagree for {row['query']}.")
        if len(paths) != SHORTLIST or not set(paths) <= reference_paths:
            raise ValueError(f"Invalid global candidate list for {row['query']}.")
    return rows


def template(instruction):
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "text", "text": "<Instruct>: " + instruction},
            {"type": "text", "text": "<Query>:"},
            {"type": "image"},
            {"type": "text", "text": "\n<Document>:"},
            {"type": "image"},
        ]},
    ]


class QwenScorer:
    def __init__(self, device):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        dtype = torch.float32
        if device.type == "cuda":
            capability, _ = torch.cuda.get_device_capability(device)
            dtype = torch.bfloat16 if capability >= 8 else torch.float16
        snapshot = snapshot_download(
            MODEL, revision=REVISION, allow_patterns=["*.json", "*.txt", "*.jinja", "model.safetensors"]
        )
        self.processor = AutoProcessor.from_pretrained(snapshot, padding_side="left")
        checkpoint = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, dtype=dtype, attn_implementation="sdpa"
        ).eval().to(device)
        vocabulary = self.processor.tokenizer.get_vocab()
        with torch.no_grad():
            head = checkpoint.lm_head.weight
            self.direction = head[vocabulary["yes"]].float() - head[vocabulary["no"]].float()
        self.model = checkpoint.model
        self.texts = {
            label: self.processor.apply_chat_template(
                template(instruction), tokenize=False, add_generation_prompt=True
            )
            for label, instruction in PROMPTS.items()
        }

    def score(self, label, image_pairs):
        import torch

        images = [image for pair in image_pairs for image in pair]
        inputs = self.processor(
            text=[self.texts[label]] * len(image_pairs), images=images,
            do_resize=False, padding=True, return_tensors="pt",
        ).to(self.device)
        grids = inputs["image_grid_thw"]
        if grids.shape[0] != len(images):
            raise ValueError("Qwen did not receive two images for every comparison.")
        with torch.inference_mode():
            hidden = self.model(**inputs, use_cache=False).last_hidden_state[:, -1].float()
            scores = (hidden @ self.direction).cpu().tolist()
        if len(scores) != len(image_pairs) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Qwen returned invalid yes/no logit margins.")
        return scores


def load_images(root, rows, workers):
    from PIL import Image

    paths = sorted({row["query"] for row in rows} |
                   {candidate["ref"] for row in rows for candidate in row["top5"]})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        resized = pool.map(lambda path: load_rgb(root / path).resize(
            IMAGE_SIZE, Image.Resampling.BICUBIC), paths)
        return dict(zip(paths, resized))


def run_scoring(rows, images, scorer, batch_queries, progress_path, metadata):
    checkpoint = json.loads(progress_path.read_text()) if progress_path.exists() else {
        "metadata": metadata, "queries": {label: [] for label in PROMPTS},
    }
    if checkpoint["metadata"] != metadata:
        raise ValueError("Saved scores belong to a different experiment configuration.")
    for label, finished in checkpoint["queries"].items():
        if [item["query"] for item in finished] != [row["query"] for row in rows[:len(finished)]]:
            raise ValueError("Saved scores do not match the expected query order.")
        for start in range(len(finished), len(rows), batch_queries):
            batch = rows[start:start + batch_queries]
            image_pairs = [
                (images[row["query"]], images[candidate["ref"]])
                for row in batch for candidate in row["top5"]
            ]
            scores = scorer.score(label, image_pairs)
            for index, row in enumerate(batch):
                offset = index * SHORTLIST
                finished.append({"query": row["query"], "scores": scores[offset:offset + SHORTLIST]})
            write_json(progress_path, checkpoint)
            print(f"{label}: {len(finished)}/{len(rows)} queries", flush=True)
    return checkpoint["queries"]


def rerank_results(rows, full_scores):
    queries, candidates = [], []
    for index, row in enumerate(rows):
        paths = [candidate["ref"] for candidate in row["top5"]]
        positive = row["ref"]
        output = {key: row[key] for key in ("condition", "sequence", "query", "ref")}
        old_rank = row["paired_rank"]
        output["dinov2_rank"] = old_rank
        output["dinov2_top1"] = paths[0]
        for label in PROMPTS:
            scores = full_scores[label][index]["scores"]
            ranked = sorted(range(SHORTLIST), key=lambda candidate: (-scores[candidate], candidate))
            output[f"{label}_rank"] = next(
                (rank for rank, position in enumerate(ranked, 1) if paths[position] == positive), old_rank
            )
            output[f"{label}_top1"] = paths[ranked[0]]
            output[f"{label}_top1_tied"] = sum(score == max(scores) for score in scores) > 1
        queries.append(output)
        for position, path in enumerate(paths):
            candidates.append({
                "query": row["query"], "condition": row["condition"], "candidate": path,
                "dinov2_position": position + 1, "paired": path == positive,
                **{label: full_scores[label][index]["scores"][position] for label in PROMPTS},
            })
    return queries, candidates


def top5_metrics(rows, rank_key, prior_key="dinov2_rank"):
    def scores(group):
        ranks = [row[rank_key] for row in group]
        return {
            "R@1": 100 * sum(rank == 1 for rank in ranks) / len(ranks),
            "R@5": 100 * sum(rank <= SHORTLIST for rank in ranks) / len(ranks),
            "MRR@5": 100 * sum(1 / rank for rank in ranks if rank <= SHORTLIST) / len(ranks),
        }

    groups = {weather: [row for row in rows if row["condition"] == weather]
              for weather in dict.fromkeys(row["condition"] for row in rows)}
    groups["all"] = rows
    changes = {
        key: {
            "gained_top1": sum(row[prior_key] != 1 and row[rank_key] == 1 for row in group),
            "lost_top1": sum(row[prior_key] == 1 and row[rank_key] != 1 for row in group),
            "queries": len(group),
        }
        for key, group in groups.items()
    }
    return {"metrics": weather_metrics(rows, scores), "top1_changes": changes}


def main():
    import torch
    import transformers

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--dinov2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-queries", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_queries <= 0 or args.workers <= 0:
        parser.error("--batch-queries and --workers must be positive.")
    rows = read_shortlists(args.dinov2, args.pairs)
    device = torch.device(args.device)
    started = time.monotonic()
    images = load_images(args.root, rows, args.workers)
    scorer = QwenScorer(device)
    metadata = {
        "model": MODEL, "revision": REVISION, "image_width_height": list(IMAGE_SIZE),
        "score": "yes logit minus no logit", "ties": "keep DINOv2 candidate order",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "precision": str(scorer.model.dtype), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "prompts": PROMPTS,
        "pairs_sha256": sha256(args.pairs), "dinov2_predictions_sha256": sha256(args.dinov2),
        "gallery": "global fixed DINOv2 Top-5",
    }
    scores = run_scoring(rows, images, scorer, args.batch_queries, args.out / "qwen_progress.json", metadata)
    queries, candidates = rerank_results(rows, scores)
    results = {"dinov2": top5_metrics(queries, "dinov2_rank")}
    for label in PROMPTS:
        if any((query[f"{label}_rank"] <= SHORTLIST) != (query["dinov2_rank"] <= SHORTLIST)
               for query in queries):
            raise ValueError("A reranker changed which queries have a match in the shortlist.")
        results[label] = top5_metrics(queries, f"{label}_rank")
    write_csv(args.out / "qwen_queries.csv", queries[0].keys(), queries)
    write_csv(args.out / "qwen_candidate_scores.csv", candidates[0].keys(), candidates)
    write_json(args.out / "qwen_reranking.json", {
        "metadata": metadata, "query_count": len(queries), "candidate_pairs_per_prompt": len(candidates),
        "results": results,
        "static_cues_vs_generic": top5_metrics(queries, "static_cues_rank", "generic_rank")["top1_changes"],
    })
    print(json.dumps({method: result["metrics"]["mean"] for method, result in results.items()}), flush=True)
    print(f"Finished in {(time.monotonic() - started) / 60:.1f} minutes.", flush=True)


if __name__ == "__main__":
    main()
