


import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text
import numpy as np
from PIL import Image, ImageOps

WEATHERS = ("fog", "night", "rain", "snow")
GROUPS = ("both", "dino_only", "resnet_only", "neither")
MODELS = ("resnet", "dinov2")
SEED = "771"
STRICT = True


INK, MUTED, RULE = "#1F2328", "#5F6670", "#C9CED4"
MODEL_COLOR = {"resnet": "#D9822B", "dinov2": "#2B6CB0"}
MODEL_NAME = {"resnet": "ResNet-50", "dinov2": "DINOv2-S/14"}
MATCH = "#1B9E77"
GROUP_COLOR = {"both": "#59626E", "dino_only": MODEL_COLOR["dinov2"],
               "resnet_only": MODEL_COLOR["resnet"], "neither": "#D8DCE1"}
GROUP_TEXT_COLOR = {"both": "white", "dino_only": "white", "resnet_only": INK, "neither": INK}
GROUP_LEGEND = {"both": "Both correct", "dino_only": "DINOv2 only",
                "resnet_only": "ResNet only", "neither": "Neither"}
GROUP_ROW = {"both": "both correct", "dino_only": "only DINOv2 correct",
             "resnet_only": "only ResNet correct", "neither": "both wrong"}
ERROR_TYPES = ("other_condition", "same_recording", "same_condition")
ERROR_LABEL = {"same_recording": "Same recording*",
               "same_condition": "Other recording,\nsame condition",
               "other_condition": "Other condition"}

SIZE_BASE, SIZE_SMALL, SIZE_TICK = 8, 7, 6
PAGE_W = 6.875


def category(p):
    resnet = p["resnet"]["paired_rank"] == 1
    dino = p["dinov2"]["paired_rank"] == 1
    return "both" if resnet and dino else "resnet_only" if resnet else "dino_only" if dino else "neither"


def digest(value):
    return hashlib.sha256((SEED + "|" + value).encode()).hexdigest()


def select_examples(rows):

    eligible = [r for r in rows if r["resnet"]["top1_score_tie_count"] == 1
                and r["dinov2"]["top1_score_tie_count"] == 1]
    buckets = {(g, w): sorted((r for r in eligible if category(r) == g and r["condition"] == w),
                             key=lambda r: digest(r["query"]))
               for g in GROUPS for w in WEATHERS}
    permutations = sorted(itertools.permutations(WEATHERS), key=lambda p: digest("|".join(p)))
    for first in permutations:
        for second in permutations:
            if any(first[i] == second[i] for i in range(4)):
                continue
            if all(buckets[(g, w)] for assignment in (first, second) for g, w in zip(GROUPS, assignment)):
                selected = [[buckets[(g, w)][0] for g, w in zip(GROUPS, assignment)]
                            for assignment in (first, second)]
                if len({r["query"] for page in selected for r in page}) == 8:
                    return selected
    raise ValueError("Unable to select eight examples across categories and weather conditions")


def recording(sequence):

    return sequence[-4:]


def frame(path):
    return int(re.search(r"frame_(\d+)", path).group(1))


def relation(p, ref_path):

    if ref_path == p["ref"]:
        return "pair", None
    condition, _, sequence = ref_path.split("/")[:3]
    if condition != p["condition"]:
        return "other_condition", condition
    if sequence == p["sequence"]:
        return "same_sequence", frame(ref_path) - frame(p["ref"])
    if recording(sequence) == recording(p["sequence"]):
        return "same_recording", None
    return "same_condition", None


def error_type(p, model):
    kind, _ = relation(p, p[model]["top5"][0]["ref"])
    return "same_recording" if kind in ("same_sequence", "same_recording") else kind


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": SIZE_BASE, "axes.titlesize": SIZE_BASE, "axes.labelsize": SIZE_BASE,
        "xtick.labelsize": SIZE_TICK, "ytick.labelsize": SIZE_TICK, "legend.fontsize": SIZE_SMALL,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.unicode_minus": False, "image.interpolation": "antialiased",
    })


def inch_axes(fig, left, bottom, width, height, **kw):
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kw)


def save(fig, outdir, name):
    fig.savefig(outdir / f"{name}.pdf", dpi=400, facecolor="white")
    fig.savefig(outdir / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def check_layout(fig, name):

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    fb = fig.bbox
    problems = []
    for i, (a, ba) in enumerate(texts):
        if ba.x0 < fb.x0 - 1 or ba.y0 < fb.y0 - 1 or ba.x1 > fb.x1 + 1 or ba.y1 > fb.y1 + 1:
            problems.append(f"outside canvas: {a.get_text()!r}")
        for b, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                problems.append(f"overlap: {a.get_text()!r} / {b.get_text()!r}")
    if problems:
        msg = f"{name}: layout check failed\n  " + "\n  ".join(problems)
        if STRICT:
            raise RuntimeError(msg)
        print("WARNING", msg)


def panel_header(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=SIZE_BASE + 1, weight="bold", ha="left", va="baseline")
    fig.text(x + 0.016, y, title, fontsize=SIZE_BASE, ha="left", va="baseline")


def overview(rows, outdir):
    n = len(rows)
    fig = plt.figure(figsize=(PAGE_W, 2.45), facecolor="white")
    title_y = 2.30 / 2.45


    ax = inch_axes(fig, 0.40, 0.40, 1.72, 1.55)
    ks = np.arange(1, 101)
    for m in MODELS:
        ranks = np.array([r[m]["paired_rank"] for r in rows])
        recall = np.array([(ranks <= k).mean() * 100 for k in ks])
        ax.plot(ks, recall, color=MODEL_COLOR[m], lw=1.6, solid_capstyle="round", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 110)
    ax.set_ylim(0, 102)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#E6E9ED", lw=0.6, zorder=0)
    ax.set_xlabel("K (log scale)", fontsize=SIZE_SMALL, labelpad=2)
    ax.set_ylabel("Recall@K (%)", fontsize=SIZE_SMALL, labelpad=2)
    ax.text(1.6, 84, MODEL_NAME["dinov2"], color=MODEL_COLOR["dinov2"], fontsize=SIZE_SMALL,
            weight="bold", ha="left", va="center")
    ax.text(2.6, 37, MODEL_NAME["resnet"], color=MODEL_COLOR["resnet"], fontsize=SIZE_SMALL,
            weight="bold", ha="left", va="center")
    panel_header(fig, 0.02, title_y, "a", "DINOv2 leads for K = 1–100")


    ax = inch_axes(fig, 2.92, 0.40, 1.90, 1.55)
    labels, ys = [], []
    rows_by = [("All", rows)] + [(w.capitalize(), [r for r in rows if r["condition"] == w]) for w in WEATHERS]
    for i, (label, subset) in enumerate(rows_by):
        y = 0 if i == 0 else i + 0.35
        counts = Counter(category(r) for r in subset)
        left = 0.0
        for g in GROUPS:
            width = 100 * counts[g] / len(subset)
            ax.barh(y, width, left=left, height=0.72, color=GROUP_COLOR[g], edgecolor="white",
                    linewidth=0.7, zorder=2)
            if width >= 6:
                ax.text(left + width / 2, y, str(counts[g]), ha="center", va="center",
                        fontsize=SIZE_TICK, color=GROUP_TEXT_COLOR[g],
                        weight="bold" if i == 0 else "normal", zorder=3)
            left += width
        labels.append(f"{label}  ({len(subset)})")
        ys.append(y)
    ax.set_yticks(ys, labels)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Share of queries (%)", fontsize=SIZE_SMALL, labelpad=2)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=GROUP_COLOR[g], edgecolor="none", label=GROUP_LEGEND[g]) for g in GROUPS]
    ax.legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(-0.02, 1.0),
              fontsize=SIZE_TICK, handlelength=0.9, handleheight=0.9, handletextpad=0.35,
              columnspacing=0.8, borderaxespad=0.15)
    panel_header(fig, 2.30 / PAGE_W, title_y, "b", "DINOv2 wins most disagreements")


    ax = inch_axes(fig, 5.62, 0.40, 1.18, 1.55)
    errors = {m: Counter(error_type(r, m) for r in rows if r[m]["paired_rank"] != 1) for m in MODELS}
    bar_h = 0.36
    for j, m in enumerate(MODELS):
        for i, e in enumerate(ERROR_TYPES):
            y = i + (j - 0.5) * (bar_h + 0.04)
            v = errors[m][e]
            ax.barh(y, v, height=bar_h, color=MODEL_COLOR[m], edgecolor="none", zorder=2)
            ax.text(v + 3, y, str(v), va="center", ha="left", fontsize=SIZE_TICK, color=INK)
            if i == 0:
                ax.text(4, y, MODEL_NAME[m], va="center", ha="left", fontsize=SIZE_TICK, weight="bold",
                        color="white" if m == "dinov2" else INK, zorder=3)
    ax.set_yticks(range(len(ERROR_TYPES)), [ERROR_LABEL[e] for e in ERROR_TYPES])
    ax.invert_yaxis()
    ax.set_xlim(0, 160)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel("Queries with wrong top-1", fontsize=SIZE_SMALL, labelpad=2)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    panel_header(fig, 4.86 / PAGE_W, title_y, "c", "Other-condition counts are similar")

    check_layout(fig, "outcomes_overview")
    save(fig, outdir, "outcomes_overview")
    return Counter(category(r) for r in rows), errors


_IMAGE_CACHE = {}


def load_image(root, path, width=480):
    key = (path, width)
    if key not in _IMAGE_CACHE:
        with Image.open(root / path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
            img = img.resize((width, round(width * img.height / img.width)), Image.Resampling.LANCZOS)
            _IMAGE_CACHE[key] = np.asarray(img)
    return _IMAGE_CACHE[key]


def tile_caption(p, path):
    kind, extra = relation(p, path)
    if kind == "pair":
        return "paired reference", MATCH, "bold"
    if kind == "same_sequence":
        return f"same seq. ID{extra:+d}", MUTED, "normal"
    if kind == "same_recording":
        return "same rec.*", MUTED, "normal"
    if kind == "same_condition":
        return f"other {p['condition']} seq.", MUTED, "normal"
    return f"{extra} seq.", MUTED, "normal"


def draw_tile(fig, rect, img, rank=None, matched=False):
    ax = fig.add_axes(rect)
    ax.imshow(img, aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_edgecolor("#B8BEC6")
    if matched:
        h, w = img.shape[:2]
        ax.add_patch(Rectangle((0, 0), w - 1, h - 1, fill=False, edgecolor=MATCH, linewidth=2.6,
                               zorder=4))
    if rank is not None:
        ax.text(0.035, 0.94, str(rank), transform=ax.transAxes, ha="left", va="top",
                fontsize=SIZE_TICK, color="white", weight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.15", fc=(0.08, 0.1, 0.12, 0.72),
                          ec="none"))
    return ax


def example_figure(examples, root, outdir, name, topk=3):

    ml, mr = 0.05, 0.03
    gap, group_gap = 0.035, 0.15
    ncols = 2 + 2 * topk
    tile_w = (PAGE_W - ml - mr - 2 * group_gap - (ncols - 3) * gap) / ncols
    tile_h = tile_w * 9 / 16
    header_h, row_head, caption_h, row_gap = 0.33, 0.17, 0.13, 0.07
    row_h = row_head + tile_h + caption_h + row_gap
    fig_h = header_h + len(examples) * row_h + 0.02
    fig = plt.figure(figsize=(PAGE_W, fig_h), facecolor="white")
    W, H = PAGE_W, fig_h

    xs, x = [], ml
    for c in range(ncols):
        xs.append(x)
        x += tile_w + (group_gap if c in (1, 1 + topk) else gap)


    top = H - 0.04
    for c, label in ((0, "Query"), (1, "Paired reference")):
        fig.text(xs[c] / W, (top - 0.13) / H, label, fontsize=SIZE_SMALL, weight="bold",
                 ha="left", va="baseline")
    for g, m in enumerate(MODELS):
        c0 = 2 + g * topk
        x0, x1 = xs[c0], xs[c0 + topk - 1] + tile_w
        fig.text(x0 / W, (top - 0.13) / H, f"{MODEL_NAME[m]}", fontsize=SIZE_SMALL, weight="bold",
                 color=MODEL_COLOR[m], ha="left", va="baseline")
        fig.text(x1 / W, (top - 0.13) / H, f"top-{topk} retrieved", fontsize=SIZE_TICK,
                 color=MUTED, ha="right", va="baseline")
        fig.add_artist(matplotlib.lines.Line2D([x0 / W, x1 / W], [(top - 0.19) / H] * 2,
                                               color=MODEL_COLOR[m], lw=1.4,
                                               solid_capstyle="butt"))
    fig.add_artist(matplotlib.lines.Line2D([xs[0] / W, (xs[1] + tile_w) / W], [(top - 0.19) / H] * 2,
                                           color=RULE, lw=1.0, solid_capstyle="butt"))

    for i, p in enumerate(examples):
        y_top = H - header_h - i * row_h
        y_tile = y_top - row_head - tile_h
        group = category(p)


        chip_y = y_top - row_head + 0.045
        fig.add_artist(FancyBboxPatch((xs[0] / W, chip_y / H), 0.07 / W, 0.07 / H,
                                      boxstyle="round,pad=0,rounding_size=0.004",
                                      transform=fig.transFigure, fc=GROUP_COLOR[group],
                                      ec="#9AA1AA" if group == "neither" else "none", lw=0.5))
        name_text = fig.text((xs[0] + 0.11) / W, chip_y / H, p["condition"].capitalize(),
                             fontsize=SIZE_SMALL, weight="bold", ha="left", va="bottom")
        name_right = name_text.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi
        fig.text((name_right + 0.05) / W, chip_y / H, f"·  {GROUP_ROW[group]}", fontsize=SIZE_SMALL,
                 color=MUTED, ha="left", va="bottom")
        for g, m in enumerate(MODELS):
            rank = p[m]["paired_rank"]
            x1 = xs[2 + g * topk + topk - 1] + tile_w
            fig.text(x1 / W, chip_y / H, f"pair ranked {rank} of {len(ROWS)}",
                     fontsize=SIZE_TICK, ha="right", va="bottom",
                     color=MATCH if rank == 1 else MUTED, weight="bold" if rank == 1 else "normal")

        cells = [(p["query"], None, False), (p["ref"], None, False)]
        for m in MODELS:
            cells += [(t["ref"], k + 1, t["ref"] == p["ref"]) for k, t in enumerate(p[m]["top5"][:topk])]
        for c, (path, rank, matched) in enumerate(cells):
            rect = [xs[c] / W, y_tile / H, tile_w / W, tile_h / H]
            draw_tile(fig, rect, load_image(root, path), rank=rank, matched=matched)
            if c >= 2:
                text, color, weight = tile_caption(p, path)
                fig.text((xs[c] + tile_w / 2) / W, (y_tile - 0.035) / H, text, fontsize=SIZE_TICK,
                         color=color, weight=weight, ha="center", va="top")

    check_layout(fig, name)
    save(fig, outdir, name)


ROWS = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.predictions).read_text())
    rows = data["predictions"]
    if len(rows) != data["metadata"]["count"] or len(rows) != 406:
        raise ValueError("Expected 406 validation queries")
    ROWS.extend(rows)
    root = Path(args.root)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    style()

    counts, errors = overview(rows, out)
    pages = select_examples(rows)
    selected = []
    for i, page in enumerate(pages, 1):
        example_figure(page, root, out, f"retrieval_examples_{i}")
        for r in page:
            selected.append({"page": i, "category": category(r), "condition": r["condition"],
                             "query": r["query"], "reference": r["ref"],
                             "resnet_top1": r["resnet"]["top5"][0]["ref"],
                             "resnet_pair_rank": r["resnet"]["paired_rank"],
                             "dinov2_top1": r["dinov2"]["top5"][0]["ref"],
                             "dinov2_pair_rank": r["dinov2"]["paired_rank"]})

    example_figure([pages[0][1], pages[1][2]], root, out, "model_comparison_examples")

    with (out / "selected_examples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=selected[0].keys()); w.writeheader(); w.writerows(selected)
    records = []
    for r in rows:
        record = {"query": r["query"], "reference": r["ref"], "condition": r["condition"],
                  "sequence": r["sequence"], "category": category(r)}
        for model in MODELS:
            d = r[model]
            record.update({f"{model}_paired_rank": d["paired_rank"],
                           f"{model}_top1_ref": d["top5"][0]["ref"],
                           f"{model}_top1_score": d["top5"][0]["score"],
                           f"{model}_top1_tie_count": d["top1_score_tie_count"],
                           f"{model}_error_type": "" if d["paired_rank"] == 1 else error_type(r, model)})
        records.append(record)
    with (out / "query_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)
    hashes = {}
    for r in rows:
        with (root / r["ref"]).open("rb") as f:
            key = hashlib.sha256(f.read()).hexdigest()
        hashes.setdefault(key, []).append(r["ref"])
    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    recall_at_k = {m: {str(k): 100 * sum(r[m]["paired_rank"] <= k for r in rows) / len(rows)
                       for k in (1, 5, 10, 20, 50, 100)} for m in MODELS}
    summary = {"n": len(rows), "counts": dict(counts),
               "weather_counts": {w: dict(Counter(category(r) for r in rows if r["condition"] == w)) for w in WEATHERS},
               "top1_error_sources": {m: {e: errors[m][e] for e in ERROR_TYPES} for m in MODELS},
               "micro_recall_at_k": recall_at_k,
               "example_selection": "Two pages each include one query per outcome and each weather exactly once; top-1 ties excluded; assignment and query selection use SHA-256 with seed 771.",
               "gallery_slots": len(rows), "byte_distinct_gallery_images": len(hashes),
               "duplicate_reference_path_groups": duplicates,
               "ties": {m: {"top1_score_tied_queries": sum(r[m]["top1_score_tie_count"] > 1 for r in rows),
                            "paired_tied_for_top1_queries": sum(r[m]["paired_rank"] == 1 and r[m]["paired_score_tie_count"] > 1 for r in rows)}
                        for m in MODELS},
               "metrics": data["metrics"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("counts", "top1_error_sources", "micro_recall_at_k")}, indent=2))


if __name__ == "__main__":
    main()
