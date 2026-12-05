"""Compare paired top-1 outcomes and export candidates for visual inspection."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath


def indexed_predictions(path, model):
    result = json.loads(path.read_text())
    records = {}
    for row in result["predictions"]:
        query = row["query"]
        if query in records:
            raise ValueError(f"Duplicate query {query} in {path}")
        prediction = row if model is None else row[model]
        records[query] = {**row, "prediction": prediction}
    if not records:
        raise ValueError(f"No predictions in {path}")
    return result["metadata"], records


def near_reference(predicted, reference, max_frame_gap):
    if predicted == reference:
        return True
    predicted, reference = PurePosixPath(predicted), PurePosixPath(reference)
    if predicted.parent != reference.parent:
        return False
    ref_frame = re.search(r"_frame_(\d+)_", reference.name)
    pred_frame = re.search(r"_frame_(\d+)_", predicted.name)
    return bool(ref_frame and pred_frame and
                abs(int(ref_frame[1]) - int(pred_frame[1])) <= max_frame_gap)


def top1_error(prediction, reference, max_frame_gap):
    if prediction["paired_rank"] == 1:
        return ""
    top1 = prediction["top5"][0]["ref"]
    if near_reference(top1, reference, max_frame_gap):
        return "nearby_frame_id"
    top_path, ref_path = PurePosixPath(top1), PurePosixPath(reference)
    if top_path.parent == ref_path.parent:
        return "same_sequence_other_frame"
    if top_path.parts[0] == ref_path.parts[0]:
        return "other_sequence_same_condition_group"
    return "other_condition_group"


def compare(before, after, max_frame_gap):
    outcomes = {
        (True, True): "both_correct",
        (False, True): "recovered",
        (True, False): "regressed",
        (False, False): "both_wrong",
    }
    details, summary = [], {}
    for query, row in sorted(before.items()):
        peer = after[query]
        for key in ("ref", "condition", "sequence"):
            if row[key] != peer[key]:
                raise ValueError(f"Different {key} for query {query}")
        a, b = row["prediction"], peer["prediction"]
        outcome = outcomes[(a["paired_rank"] == 1, b["paired_rank"] == 1)]
        record = {
            "condition": row["condition"], "outcome": outcome, "query": query,
            "reference": row["ref"], "before_rank": a["paired_rank"], "after_rank": b["paired_rank"],
            "before_top1": a["top5"][0]["ref"], "after_top1": b["top5"][0]["ref"],
            "before_top1_ties": a["top1_score_tie_count"], "after_top1_ties": b["top1_score_tie_count"],
        }
        for label, pred in (("before", a), ("after", b)):
            record[f"{label}_top1_error"] = top1_error(pred, row["ref"], max_frame_gap)
            for k in (1, 5):
                record[f"{label}_strict_r{k}"] = pred["paired_rank"] <= k
                record[f"{label}_relaxed_r{k}"] = record[f"{label}_strict_r{k}"] or any(
                    near_reference(candidate["ref"], row["ref"], max_frame_gap)
                    for candidate in pred["top5"][:k]
                )
        details.append(record)

    for weather in sorted({r["condition"] for r in details}) + ["all"]:
        rows = [r for r in details if weather == "all" or r["condition"] == weather]
        summary[weather] = {
            "queries": len(rows),
            "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "top1_errors": {
                label: dict(Counter(r[f"{label}_top1_error"] for r in rows if r[f"{label}_top1_error"]))
                for label in ("before", "after")
            },
            **{field: 100 * sum(r[field] for r in rows) / len(rows)
               for field in rows[0] if "_strict_r" in field or "_relaxed_r" in field},
        }
    return details, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--before-model", default="dinov2",
                        help="model key in the team's nested predictions, or 'flat'")
    parser.add_argument("--after-model", default="flat",
                        help="model key for the second input, or 'flat'")
    parser.add_argument("--max-frame-gap", default=20, type=int)
    parser.add_argument("--outdir", default=Path("outputs/failure_analysis"), type=Path)
    args = parser.parse_args()
    if args.max_frame_gap < 0:
        parser.error("frame gap cannot be negative")
    before_meta, before = indexed_predictions(
        args.before, None if args.before_model == "flat" else args.before_model
    )
    after_meta, after = indexed_predictions(
        args.after, None if args.after_model == "flat" else args.after_model
    )
    if before.keys() != after.keys() or any(
        before_meta.get(field) != after_meta.get(field) for field in ("split", "pairs_sha256")
    ):
        parser.error("both files must use the same split, pair list, and query set")
    rows, counts = compare(before, after, args.max_frame_gap)
    shortlist = []
    for weather in sorted({r["condition"] for r in rows}):
        for outcome in ("recovered", "regressed", "both_wrong"):
            candidates = [
                r for r in rows if r["condition"] == weather and r["outcome"] == outcome
                and r["before_top1_ties"] == r["after_top1_ties"] == 1
            ]
            if candidates:
                shortlist.append(max(
                    candidates, key=lambda r: abs(r["after_rank"] - r["before_rank"])
                ))
    args.outdir.mkdir(parents=True, exist_ok=True)
    for filename, records in (("query_comparison.csv", rows), ("review_examples.csv", shortlist)):
        with (args.outdir / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(records)
    (args.outdir / "summary.json").write_text(json.dumps({
        "split": before_meta["split"],
        "relaxed_metric": f"same reference folder and frame ID within {args.max_frame_gap}; a filename proxy",
        "before": {"file": str(args.before), "model": args.before_model},
        "after": {"file": str(args.after), "model": args.after_model},
        "results": counts,
    }, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
