import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from eval_vlm_fusion import normalized, recording, reordered_rank
from eval_vlm_rerank import read_shortlists
from eval_vlm_retrieval import WEATHER, load_rgb, sha256, weather_metrics, write_csv, write_json


LIGHTGLUE_REVISION = "5a650c444718caffc2669dc0094cde908f42dd73"
FEATURE_SCALE = 768
MAX_KEYPOINTS = 1024
QWEN_PRIOR_WEIGHT = 0.625
WEIGHTS = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
GEOMETRY = ("whole_image", "qwen_landmarks", "shifted_landmarks")
METHODS = ("dinov2", "previous_fusion", *GEOMETRY, *(f"fused_{mode}" for mode in GEOMETRY))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def score_matches(inliers, left, right, shift_left, shift_right):
    return {
        "whole_image": math.log1p(int(inliers.sum())),
        "qwen_landmarks": math.log1p(float((inliers * (1 + 0.5 * left + 0.5 * right)).sum())),
        "shifted_landmarks": math.log1p(float(
            (inliers * (1 + 0.5 * shift_left + 0.5 * shift_right)).sum()
        )),
        "inliers": int(inliers.sum()),
        "inliers_at_both_landmarks": int((inliers & left & right).sum()),
        "inliers_at_one_or_both_landmarks": int((inliers & (left | right)).sum()),
        "inliers_at_both_shifted_landmarks": int((inliers & shift_left & shift_right).sum()),
    }


def inside_boxes(points, landmarks, offset=None):
    import numpy as np

    if offset is not None:
        points = (points - np.asarray(offset)) % 1
    included = np.zeros(len(points), dtype=bool)
    for item in landmarks:
        x1, y1, x2, y2 = item["xyxy"]
        x, y = points.T
        included |= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    return included


def shift_for(name):
    digest = hashlib.sha256(name.encode()).digest()
    return tuple(0.2 + 0.6 * byte / 255 for byte in digest[:2])


class GeometryMatcher:
    def __init__(self, device):
        import cv2
        from lightglue import LightGlue, SuperPoint

        self.device = device
        cv2.setNumThreads(1)
        self.extractor = SuperPoint(max_num_keypoints=MAX_KEYPOINTS).eval().to(device)
        self.matcher = LightGlue(features="superpoint").eval().to(device)
        self.images = {}

    def image_features(self, root, path):
        import numpy as np
        import torch

        if path not in self.images:
            rgb = load_rgb(root / path)
            image = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255).to(self.device)
            with torch.inference_mode():
                features = self.extractor.extract(image, resize=FEATURE_SCALE)
            self.images[path] = {key: value.cpu() for key, value in features.items()}
        return self.images[path]

    def points(self, query, reference):
        import numpy as np
        import torch

        original = (query, reference)
        if min(len(item["keypoints"][0]) for item in original) < 8:
            return (np.empty((0, 2)),) * 4
        moved = [{key: value.to(self.device) for key, value in item.items()} for item in original]
        with torch.inference_mode():
            matches = self.matcher({"image0": moved[0], "image1": moved[1]})["matches"][0].cpu()
        relative, scaled = [], []
        for dimension, item in enumerate(original):
            coords = item["keypoints"][0][matches[:, dimension]].numpy()
            size = item["image_size"][0].numpy()
            relative.append(coords / size)
            scaled.append(coords * FEATURE_SCALE / size.max())
        return *relative, *scaled

    def measure(self, root, query, reference, boxes):
        import cv2
        import numpy as np

        features = [self.image_features(root, name) for name in (query, reference)]
        left, right, pixels_left, pixels_right = self.points(*features)
        inliers = np.zeros(len(left), dtype=bool)
        if len(left) >= 8:
            cv2.setRNGSeed(0)
            matrix, mask = cv2.findFundamentalMat(
                pixels_left, pixels_right, cv2.USAC_MAGSAC, 1.5, 0.999, 10000
            )
            if matrix is not None and mask is not None:
                inliers = mask.ravel().astype(bool)
        left_boxes, right_boxes = (boxes[name]["landmarks"] for name in (query, reference))
        return {
            **score_matches(
                inliers, inside_boxes(left, left_boxes), inside_boxes(right, right_boxes),
                inside_boxes(left, left_boxes, shift_for(query)),
                inside_boxes(right, right_boxes, shift_for(reference)),
            ),
            "matches": len(left),
        }


def run_matching(rows, cache, args):
    import cv2
    import torch

    boxes = cache["images"]
    required = {row["query"] for row in rows} | {
        item["ref"] for row in rows for item in row["top5"]
    }
    if required - set(boxes):
        raise ValueError(f"Grounding cache lacks {len(required - set(boxes))} images.")
    device = torch.device(args.device)
    metadata = {
        "shortlist_sha256": sha256(args.dinov2), "grounding_sha256": sha256(args.landmarks),
        "matcher": "SuperPoint + LightGlue", "matcher_revision": LIGHTGLUE_REVISION,
        "feature_long_edge": FEATURE_SCALE, "max_keypoints": MAX_KEYPOINTS,
        "geometry": "USAC_MAGSAC fundamental matrix", "threshold_scaled_pixels": 1.5,
        "opencv": cv2.__version__, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    }
    checkpoint = args.out / "geometry_progress.json"
    ready = json.loads(checkpoint.read_text()) if checkpoint.exists() else {
        "metadata": metadata, "queries": {},
    }
    if ready["metadata"] != metadata:
        raise ValueError("Geometry cache does not match this experiment.")
    pending = [row for row in rows if row["query"] not in ready["queries"]]
    if pending:
        matcher = GeometryMatcher(device)
        for index, row in enumerate(pending, 1):
            query = row["query"]
            ready["queries"][query] = [
                {"candidate": item["ref"], **matcher.measure(args.root, query, item["ref"], boxes)}
                for item in row["top5"]
            ]
            if index % 8 == 0 or index == len(pending):
                write_json(checkpoint, ready)
                print(f"Matched {len(ready['queries'])}/{len(rows)} queries", flush=True)
    return ready


def rank_candidates(rows, measurements, qwen):
    ranks = []
    rank_prior = normalized([-math.log(i) for i in range(1, 6)])
    for row in rows:
        query, ref = row["query"], row["ref"]
        initial = row["paired_rank"]
        items = measurements[query]
        paths = [item["candidate"] for item in items]
        if paths != [item["ref"] for item in row["top5"]] or paths != [item["candidate"] for item in qwen[query]]:
            raise ValueError(f"Mismatched candidate order for {query}.")
        qwen_scores = normalized([float(item["static_cues"]) for item in qwen[query]])
        prior = [(1 - QWEN_PRIOR_WEIGHT) * d + QWEN_PRIOR_WEIGHT * q for d, q in zip(rank_prior, qwen_scores)]
        result = {
            "condition": row["condition"], "recording": recording(row["sequence"]),
            "query": query, "ref": ref, "dinov2": initial,
            "previous_fusion": reordered_rank(paths, prior, ref, initial),
            "weights": {},
        }
        prior = normalized(prior)
        for mode in GEOMETRY:
            scores = normalized([item[mode] for item in items])
            result[mode] = reordered_rank(paths, scores, ref, initial)
            result["weights"][mode] = {
                weight: reordered_rank(paths, [
                    (1 - weight) * p + weight * s for p, s in zip(prior, scores)
                ], ref, initial)
                for weight in WEIGHTS
            }
        ranks.append(result)
    return ranks


def held_out_weights(rows):
    decisions = {}
    for group in sorted({row["recording"] for row in rows}):
        train = [row for row in rows if row["recording"] != group]
        test = [row for row in rows if row["recording"] == group]
        decisions[group] = {}
        for mode in GEOMETRY:
            values = {
                weight: weather_metrics(train, lambda subset: {
                    "r1": mean(row["weights"][mode][weight] == 1 for row in subset)
                })["mean"]["r1"]
                for weight in WEIGHTS
            }
            selected = max(WEIGHTS, key=lambda weight: (values[weight], -weight))
            decisions[group][mode] = selected
            for row in test:
                row[f"fused_{mode}"] = row["weights"][mode][selected]
    return decisions


def summarize(rows, nearby, method):
    metrics = weather_metrics(rows, lambda group: {
        "R@1": 100 * mean(row[method] == 1 for row in group),
        "R@5": 100 * mean(row[method] <= 5 for row in group),
        "MRR@5": 100 * mean(1 / row[method] if row[method] <= 5 else 0 for row in group),
    })
    changes = {}
    for condition in (*WEATHER, "all"):
        group = [row for row in rows if condition == "all" or row["condition"] == condition]
        changes[condition] = {
            "gained_top1": sum(row["previous_fusion"] != 1 and row[method] == 1 for row in group),
            "lost_top1": sum(row["previous_fusion"] == 1 and row[method] != 1 for row in group),
        }
    return {
        "metrics": metrics, "changes_vs_previous_fusion": changes,
        "correct_on_original_nearby_frame_errors": sum(row[method] == 1 and row["query"] in nearby for row in rows),
        "correct_on_night_nearby_frame_errors": sum(
            row[method] == 1 and row["query"] in nearby and row["condition"] == "night" for row in rows
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=Path("pairs.csv"))
    parser.add_argument("--dinov2", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--qwen-scores", type=Path, required=True)
    parser.add_argument("--failure-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rows = read_shortlists(args.dinov2, args.pairs)
    landmarks = json.loads(args.landmarks.read_text())
    if landmarks["metadata"]["shortlist_sha256"] != sha256(args.dinov2):
        raise ValueError("Landmarks and the shortlist use different inputs.")
    qwen = defaultdict(list)
    for item in read_csv(args.qwen_scores):
        qwen[item["query"]].append(item)
    failure = {item["query"]: item for item in read_csv(args.failure_audit)}
    if set(failure) != {row["query"] for row in rows}:
        raise ValueError("Failure analysis uses a different validation split.")
    nearby = {key for key, item in failure.items() if item["after_top1_error"] == "nearby_frame_id"}
    measurements = run_matching(rows, landmarks, args)
    ranks = rank_candidates(rows, measurements["queries"], qwen)
    folds = held_out_weights(ranks)
    if any((row[method] <= 5) != (row["dinov2"] <= 5) for row in ranks for method in METHODS):
        raise ValueError("Geometry changed shortlist membership.")
    fields = ["condition", "recording", "query", "ref", *METHODS]
    write_csv(args.out / "landmark_query_ranks.csv", fields, [
        {key: row[key] for key in fields} for row in ranks
    ])
    pairs = [{"condition": row["condition"], "query": row["query"], "position": index, **item}
             for row in rows for index, item in enumerate(measurements["queries"][row["query"]], 1)]
    write_csv(args.out / "landmark_pair_scores.csv", pairs[0].keys(), pairs)
    results = {method: summarize(ranks, nearby, method) for method in METHODS}
    write_json(args.out / "landmark_metrics.json", {
        "query_count": len(rows), "pair_count": len(pairs), "recording_count": len(folds),
        "nearby_frame_errors": len(nearby),
        "nearby_frame_night_errors": sum(row["condition"] == "night" and row["query"] in nearby for row in rows),
        "grounding_status": dict(Counter(item["status"] for item in landmarks["images"].values())),
        "geometry_metadata": measurements["metadata"], "qwen_scores_sha256": sha256(args.qwen_scores),
        "weight_grid": WEIGHTS, "fold_weights": folds, "results": results,
    })
    print(json.dumps({method: value["metrics"]["mean"] for method, value in results.items()}), flush=True)


if __name__ == "__main__":
    main()
