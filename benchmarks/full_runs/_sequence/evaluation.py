"""Full-catalog ranking with seen-item filtering and deterministic tie breaks."""

import torch


def rank_catalog(scores, target_ids, item_ids, seen):
    if not torch.isfinite(scores).all():
        raise ValueError("Found a non-finite catalog score before ranking.")
    target = target_ids[:, None] - 1
    positive = scores.gather(1, target)
    scores.masked_fill_(torch.as_tensor(seen.toarray(), device=scores.device), -torch.inf)
    scores.scatter_(1, target, positive)  # Retain the target even if it was seen before.
    ahead = (scores > positive).sum(dim=1)
    tied = scores == positive
    # Break top-k ties by ascending item ID; AUC assigns tied pairs half credit.
    rank = 1 + ahead + (tied & (item_ids < target_ids[:, None])).sum(dim=1)
    negatives = torch.isfinite(scores).sum(dim=1) - 1
    auc = 1 - (ahead + 0.5 * (tied.sum(dim=1) - 1)) / negatives
    return rank, auc


def ranking_metrics(ranks, aucs=None):
    rank = torch.cat(ranks)
    result = {} if aucs is None else {"GAUC": torch.cat(aucs).nanmean().item()}
    for k in (5, 10):
        hit = rank <= k
        result[f"Recall@{k}"] = result[f"Hit@{k}"] = hit.float().mean().item()
        result[f"NDCG@{k}"] = (hit / torch.log2(rank + 1)).mean().item()
    return result
