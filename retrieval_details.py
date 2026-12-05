"""Per-query ranks for the project's paired-reference retrieval metric."""

import torch


def paired_ranks(scores, positive_indices):
    positive_scores = scores.gather(1, positive_indices[:, None])
    # The shared evaluator counts only references with strictly higher scores.
    return 1 + (scores > positive_scores).sum(dim=1)


def recall_at_k(ranks):
    return {f"R@{k}": (ranks <= k).float().mean().item() * 100 for k in (1, 5)}


def describe_predictions(scores, query_rows, reference_rows, positive_indices):
    ranks = paired_ranks(scores, positive_indices)
    order = scores.argsort(dim=1, descending=True, stable=True)
    records = []
    for i, row in enumerate(query_rows):
        rank = ranks[i].item()
        positive = positive_indices[i].item()
        top_indices = order[i, :5].tolist()
        if rank <= 5:
            if positive in top_indices:
                top_indices.remove(positive)
            top_indices.insert(rank - 1, positive)
        top = [
            {"ref": reference_rows[j]["ref"], "score": scores[i, j].item()}
            for j in top_indices[:5]
        ]
        records.append({
            **{key: row[key] for key in ("query", "ref", "condition", "sequence")},
            "paired_rank": rank,
            "top1_score_tie_count": int((scores[i] == scores[i].max()).sum()),
            "top5": top,
        })
    return records
