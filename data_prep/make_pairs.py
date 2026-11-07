"""Build the ACDC query/reference pair list for the retrieval task.

Usage:
    python make_pairs.py --root C:\\acdc\\rgb_anon --out pairs.csv

Paths in the CSV are relative to --root (with forward slashes), so the same
CSV works on the local machine and on the GCP VM; only --root changes.

Pairing rule (verified on fog/val/GOPR0476):
    {cond}/{split}/{seq}/{seq}_frame_{n}_rgb_anon.png
 -> {cond}/{split}_ref/{seq}/{seq}_frame_{n}_rgb_ref_anon.png
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

CONDITIONS = ["fog", "night", "rain", "snow"]
SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the rgb_anon folder")
    ap.add_argument("--out", default="pairs.csv")
    args = ap.parse_args()
    root = Path(args.root)

    rows, missing = [], []
    for cond in CONDITIONS:
        for split in SPLITS:
            for q in sorted((root / cond / split).rglob("*_rgb_anon.png")):
                seq = q.parent.name
                ref = (root / cond / f"{split}_ref" / seq /
                       q.name.replace("_rgb_anon.png", "_rgb_ref_anon.png"))
                if not ref.exists():
                    missing.append(str(q))
                    continue
                rows.append({
                    "split": split,
                    "condition": cond,
                    "sequence": seq,
                    "query": q.relative_to(root).as_posix(),
                    "ref": ref.relative_to(root).as_posix(),
                })

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "condition", "sequence", "query", "ref"])
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} pairs to {args.out}")
    print("pairs per (split, condition):")
    for (s, c), n in sorted(Counter((r["split"], r["condition"]) for r in rows).items()):
        print(f"  {s}/{c}: {n}")
    print(f"sequences: {len({(r['condition'], r['split'], r['sequence']) for r in rows})}")
    if missing:
        print(f"WARNING: {len(missing)} queries have no matching ref, e.g. {missing[:3]}")
    else:
        print("OK: every query has a matching ref image")


if __name__ == "__main__":
    main()
