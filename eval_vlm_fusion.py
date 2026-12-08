import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from eval_vlm_retrieval import WEATHER, sha256, weather_metrics, write_csv, write_json


WEIGHTS = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
WEATHER_PRIOR_QUERIES = 12
METHODS = (
    "dinov2",
    "qwen_static",
    "fixed_blend",
    "held_out_global_blend",
    "held_out_weather_switch",
    "held_out_weather_blend",
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def recording(sequence):
    match = re.fullmatch(r"(?:GOPR|GP\d{2})(\d{4})", sequence)
    return match.group(1) if match else sequence


def normalized(scores):
    center = mean(scores)
    scale = pstdev(scores)
    return [(value - center) / scale if scale else 0.0 for value in scores]


def reordered_rank(paths, scores, positive, incoming_rank):
    order = sorted(range(len(paths)), key=lambda index: -scores[index])
    rank = next((rank for rank, index in enumerate(order, 1) if paths[index] == positive), incoming_rank)
    return rank


def read_queries(queries_path, candidates_path):
    candidates = defaultdict(list)
    for row in read_csv(candidates_path):
        candidates[row["query"]].append(row)
    queries = read_csv(queries_path)
    if len(queries) != len(candidates) or len({row["query"] for row in queries}) != len(queries):
        raise ValueError("Expected one unique ranking per query.")
    for row in queries:
        options = sorted(candidates[row["query"]], key=lambda item: int(item["dinov2_position"]))
        if [int(option["dinov2_position"]) for option in options] != [1, 2, 3, 4, 5]:
            raise ValueError(f"Invalid shortlist for {row['query']}.")
        if any(option["condition"] != row["condition"] for option in options):
            raise ValueError(f"Inconsistent query weather for {row['query']}.")
        paths = [option["candidate"] for option in options]
        qwen = [float(option["static_cues"]) for option in options]
        if not all(math.isfinite(score) for score in qwen):
            raise ValueError(f"Invalid Qwen scores for {row['query']}.")
        row["recording"] = recording(row["sequence"])
        row["dinov2"] = int(row["dinov2_rank"])
        row["qwen_static"] = int(row["static_cues_rank"])
        dino_score = normalized([-math.log(position) for position in range(1, 6)])
        qwen_score = normalized(qwen)
        row["blended"] = {}
        for weight in WEIGHTS:
            scores = [(1 - weight) * d + weight * q for d, q in zip(dino_score, qwen_score)]
            row["blended"][weight] = reordered_rank(paths, scores, row["ref"], row["dinov2"])
        if row["blended"][0.0] != row["dinov2"] or row["blended"][1.0] != row["qwen_static"]:
            raise ValueError(f"Saved ranks do not match reconstructed rankings for {row['query']}.")
    return queries


def recall_by_weight(rows, weight):
    return weather_metrics(rows, lambda group: {
        "r1": mean(row["blended"][weight] == 1 for row in group),
    })["mean"]["r1"]


def held_out_predictions(rows):
    recordings = sorted({row["recording"] for row in rows})
    decisions = {}
    for group in recordings:
        train = [row for row in rows if row["recording"] != group]
        test = [row for row in rows if row["recording"] == group]
        global_accuracy = {weight: recall_by_weight(train, weight) for weight in WEIGHTS}
        global_weight = max(WEIGHTS, key=lambda weight: (global_accuracy[weight], -weight))
        decisions[group] = {"global_weight": global_weight, "weather": {}}
        for condition in sorted({row["condition"] for row in test}):
            subset = [row for row in train if row["condition"] == condition]
            counts = {
                weight: sum(row["blended"][weight] == 1 for row in subset) for weight in WEIGHTS
            }
            switch = 1.0 if counts[1.0] > counts[0.0] else 0.0
            adapted = max(WEIGHTS, key=lambda weight: (
                counts[weight] + WEATHER_PRIOR_QUERIES * global_accuracy[weight], -weight,
            ))
            decisions[group]["weather"][condition] = {
                "training_queries": len(subset), "switch_weight": switch, "blend_weight": adapted,
            }
            for row in test:
                if row["condition"] != condition:
                    continue
                row["fixed_blend"] = row["blended"][0.5]
                row["held_out_global_blend"] = row["blended"][global_weight]
                row["held_out_weather_switch"] = row["blended"][switch]
                row["held_out_weather_blend"] = row["blended"][adapted]
    return decisions


def aggregate(rows, method):
    def report(group):
        return {
            "R@1": 100 * mean(row[method] == 1 for row in group),
            "R@5": 100 * mean(row[method] <= 5 for row in group),
            "MRR@5": 100 * mean(1 / row[method] if row[method] <= 5 else 0 for row in group),
        }

    changes = {}
    for weather in (*WEATHER, "all"):
        group = [row for row in rows if weather == "all" or row["condition"] == weather]
        changes[weather] = {
            "gained_top1": sum(row["dinov2"] != 1 and row[method] == 1 for row in group),
            "lost_top1": sum(row["dinov2"] == 1 and row[method] != 1 for row in group),
        }
    return {"metrics": weather_metrics(rows, report), "top1_changes": changes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    queries = args.runs / "qwen_queries.csv"
    candidates = args.runs / "qwen_candidate_scores.csv"
    rows = read_queries(queries, candidates)
    decisions = held_out_predictions(rows)
    if any((row[method] <= 5) != (row["dinov2"] <= 5) for method in METHODS for row in rows):
        raise ValueError("A reranker changed shortlist membership.")
    fields = ["condition", "sequence", "recording", "query", "ref", *METHODS]
    write_csv(args.out / "fusion_queries.csv", fields, [
        {key: row[key] for key in fields} for row in rows
    ])
    results = {method: aggregate(rows, method) for method in METHODS}
    write_json(args.out / "fusion_metrics.json", {
        "split": "existing ACDC validation queries, leave-one-query-recording-out",
        "queries_sha256": sha256(queries), "candidates_sha256": sha256(candidates),
        "query_count": len(rows), "recording_count": len(decisions),
        "weight_grid": WEIGHTS, "weather_prior_queries": WEATHER_PRIOR_QUERIES,
        "fold_decisions": decisions, "results": results,
    })
    print(json.dumps({key: value["metrics"]["mean"] for key, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
