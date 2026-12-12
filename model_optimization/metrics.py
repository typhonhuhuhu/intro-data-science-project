import heapq

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, log_loss,
                             precision_recall_curve)


def ratios(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def cm_metrics(cm):
    diag = np.diag(cm)
    precision = ratios(diag, cm.sum(axis=0))
    recall = ratios(diag, cm.sum(axis=1))
    f1 = ratios(2 * precision * recall, precision + recall)
    return {"accuracy": float(diag.sum() / max(cm.sum(), 1)), "macro_f1": float(f1.mean()),
            "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
            "support": cm.sum(axis=1).tolist(), "confusion": cm.tolist(),
            "extreme": float(cm[-1, 0] / max(cm[-1].sum(), 1))}


def top_pick(score, budget):
    k = int(np.ceil(len(score) * budget))
    choice = np.zeros(len(score), dtype=bool)
    choice[np.argsort(-score, kind="stable")[:k]] = True
    return choice


def top_metrics(y, score, budget):
    picked = top_pick(score, budget)
    positive = int(y.sum())
    hits = int(y[picked].sum())
    coverage = hits / max(1, positive)
    return {"hits": hits, "selected": int(picked.sum()), "coverage": coverage,
            "precision": float(hits / max(1, picked.sum())), "lift": float(coverage / (picked.mean() or 1))}


def binary_threshold(y, score, target_recall):
    precision, recall, thresholds = precision_recall_curve(y, score)
    feasible = np.flatnonzero(recall[:-1] >= target_recall)
    if not len(feasible):
        return 0.5
    rank = np.lexsort((-thresholds[feasible], -precision[:-1][feasible]))
    return float(thresholds[feasible[rank[0]]])


def decision_weights(y, p, enabled):
    if not enabled:
        return [1.0, 1.0, 1.0]
    best = (-1, None)
    for short in (.7, .85, 1., 1.15, 1.3):
        for long in (.75, .9, 1., 1.15, 1.35, 1.55):
            w = [short, 1., long]
            scores = cm_metrics(confusion_matrix(y, (p * w).argmax(axis=1), labels=[0, 1, 2]))
            quality = scores["macro_f1"]
            if quality > best[0]:
                best = quality, w
    return best[1]


def probabilities_metrics(y, p, pred, task):
    n_classes = p.shape[1]
    m = cm_metrics(confusion_matrix(y, pred, labels=np.arange(n_classes)))
    hit = y == (n_classes - 1)
    one_hot = np.eye(n_classes)[y]
    m.update(n=len(y), ap=float(average_precision_score(hit, p[:, -1])) if hit.any() else 0.0,
             log_loss=float(log_loss(y, p, labels=np.arange(n_classes))),
             brier=float(np.mean(np.sum((p - one_hot) ** 2, axis=1))),
             top10=top_metrics(hit, p[:, -1], 0.1), top20=top_metrics(hit, p[:, -1], 0.2))
    return m


def ordinal_pair(first, second):
    violation = first < second
    avg = (first[violation] + second[violation]) / 2
    first, second = first.copy(), second.copy()
    first[violation] = second[violation] = avg
    return np.column_stack([1 - first, first - second, second]), float(violation.mean())


def weekly_blocks(time):
    week = (time // 86400 + 3) // 7
    _, idx = np.unique(week, return_inverse=True)
    return idx.ravel()


def paired(y, pred, baseline, time, task, seed, n_boot, p=None, base_p=None):
    """Resample paired week-level sufficient statistics.

    A priority decision is computed once on each intact quarter before resampling.
    Thus its interval treats the realized top-budget cutoff as fixed.
    """
    block = weekly_blocks(time)
    rng = np.random.default_rng(seed)
    count = int(block.max()) + 1
    sampled = rng.integers(0, count, size=(n_boot, count))
    if task == "severity":
        a = top_pick(p, .1)
        b = top_pick(base_p, .1)
        hit_diff = np.bincount(block, weights=y * (a.astype(int) - b.astype(int)))
        total = np.bincount(block, weights=y)
        estimates = ratios(hit_diff[sampled].sum(axis=1), total[sampled].sum(axis=1))
        point = hit_diff.sum() / max(1, total.sum())
    else:
        cells = 3 * y + pred
        base_cells = 3 * y + baseline
        a = np.bincount(block * 9 + cells, minlength=count * 9).reshape(count, 3, 3)
        b = np.bincount(block * 9 + base_cells, minlength=count * 9).reshape(count, 3, 3)
        def fn(value):
            diagonal = np.diagonal(value, axis1=-2, axis2=-1)
            return ratios(2 * diagonal, value.sum(axis=-1) + value.sum(axis=-2)).mean(axis=-1)
        estimates = fn(a[sampled].sum(axis=1)) - fn(b[sampled].sum(axis=1))
        point = fn(a.sum(axis=0)) - fn(b.sum(axis=0))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"point": float(point), "low": float(low), "high": float(high), "week_n": count}


def queue_finish(time, region, scores, service_min):
    finish = np.empty(len(time), dtype=np.int64)
    order = np.argsort(region, kind="stable")
    ranked_regions = region[order]
    boundaries = np.r_[0, np.flatnonzero(ranked_regions[1:] != ranked_regions[:-1]) + 1, len(order)]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        ids = order[left:right]
        # Caller provides chronological, stable arrival order.
        arrivals, priority = time[ids], scores[ids]
        todo = []
        j = 0
        clock = int(arrivals[0])
        while j < len(ids) or todo:
            if not todo:
                clock = max(clock, int(arrivals[j]))
            while j < len(ids) and arrivals[j] <= clock:
                heapq.heappush(todo, (-float(priority[j]), j))
                j += 1
            _, index = heapq.heappop(todo)
            clock += service_min * 60
            finish[ids[index]] = clock
    return (finish - time) / 60
