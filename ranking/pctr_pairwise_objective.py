"""Custom IDCG-weighted pairwise logistic objective for experiment 33."""
from __future__ import annotations

import math

import numba
import numpy as np


@numba.njit(cache=True)
def _rank_indices(scores, item_order):
    # Stable merge sort with explicit item_id tie breaking, O(n log n).
    n = len(scores)
    order = np.argsort(item_order)
    scratch = np.empty(n, dtype=np.int64)
    width = 1
    while width < n:
        left = 0
        while left < n:
            mid = min(left + width, n)
            right = min(left + 2 * width, n)
            i, j, out = left, mid, left
            while i < mid and j < right:
                a, b = order[i], order[j]
                if scores[a] > scores[b] or (scores[a] == scores[b] and item_order[a] < item_order[b]):
                    scratch[out] = a
                    i += 1
                else:
                    scratch[out] = b
                    j += 1
                out += 1
            while i < mid:
                scratch[out] = order[i]
                i += 1
                out += 1
            while j < right:
                scratch[out] = order[j]
                j += 1
                out += 1
            left = right
        order, scratch = scratch, order
        width *= 2
    return order


@numba.njit(cache=True)
def _accumulate(labels, starts, sizes, ideals, base, current, item_order,
                divisor, dynamic_rank, want_gradient):
    n = labels.size
    grad = np.zeros(n, dtype=np.float64)
    hess = np.zeros(n, dtype=np.float64)
    total_weight = 0.0
    pair_count = 0
    for group in range(sizes.size):
        start = starts[group]
        size = sizes[group]
        ideal = ideals[group]
        if ideal <= 0.0 or size <= 1:
            continue
        if dynamic_rank:
            rank_score = base[start:start + size] + current[start:start + size]
        else:
            rank_score = base[start:start + size]
        order = _rank_indices(rank_score, item_order[start:start + size])
        top = min(10, size)
        for r in range(top):
            i = start + order[r]
            di = 1.0 / math.log2(r + 2.0)
            for other_rank in range(size):
                if r < top and other_rank < r:
                    continue
                j = start + order[other_rank]
                if i == j:
                    continue
                yi = labels[i]
                yj = labels[j]
                if yi == yj:
                    continue
                dj = 1.0 / math.log2(other_rank + 2.0) if other_rank < top else 0.0
                delta_discount = abs(di - dj)
                if delta_discount == 0.0:
                    continue
                if yi > yj:
                    high, low = i, j
                    gain_diff = yi - yj
                else:
                    high, low = j, i
                    gain_diff = yj - yi
                raw_weight = delta_discount * gain_diff / ideal
                if not want_gradient:
                    total_weight += raw_weight
                    pair_count += 1
                    continue
                weight = raw_weight / divisor
                diff = (base[high] + current[high]) - (base[low] + current[low])
                # p = sigmoid(-diff), evaluated without overflow.
                if diff >= 0.0:
                    z = math.exp(-diff)
                    p = z / (1.0 + z)
                else:
                    p = 1.0 / (1.0 + math.exp(diff))
                g = weight * p
                h = weight * p * (1.0 - p)
                grad[high] -= g
                grad[low] += g
                hess[high] += h
                hess[low] += h
    if want_gradient:
        for i in range(n):
            if hess[i] < 1e-12:
                hess[i] = 1e-12
        return grad, hess, total_weight, pair_count
    return grad, hess, total_weight, pair_count


def fixed_pair_scale(labels, starts, sizes, ideals, base, item_order):
    """Mean nonzero raw pair weight under initial b, shared by both variants."""
    y = np.asarray(labels, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    ideals = np.asarray(ideals, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    order = np.asarray(item_order, dtype=np.int64)
    _, _, weight_sum, count = _accumulate(
        y, starts, sizes, ideals, base, np.zeros_like(base), order,
        1.0, False, False,
    )
    if count == 0 or weight_sum <= 0.0:
        raise ValueError('No nonzero pair weights in active training groups')
    return float(weight_sum / count), int(count)


def item_order_codes(item_ids):
    """Integer codes preserving string item_id ascending order for Numba ties."""
    ids = np.asarray(item_ids).astype(str)
    unique = np.unique(ids)
    return np.searchsorted(unique, ids).astype(np.int64, copy=False)


def pctr_position_baseline(pctr, item_ids, starts, sizes):
    """b=1-(midrank-1)/(n-1); pCTR desc, average ties, missing last."""
    pctr = np.asarray(pctr, dtype=np.float64)
    item_ids = np.asarray(item_ids).astype(str)
    starts = np.asarray(starts, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    if len(pctr) != len(item_ids):
        raise ValueError('pCTR and item_id arrays must align')
    out = np.empty(len(pctr), dtype=np.float64)
    for start, size in zip(starts, sizes):
        values = pctr[start:start + size].copy()
        values[~np.isfinite(values)] = -np.inf
        local_ids = item_ids[start:start + size]
        order = np.lexsort((local_ids, -values))
        left = 0
        while left < size:
            value = values[order[left]]
            right = left + 1
            while right < size and values[order[right]] == value:
                right += 1
            midrank_zero_based = (left + right - 1) / 2.0
            b = 1.0 - midrank_zero_based / max(1, size - 1)
            for position in range(left, right):
                out[start + order[position]] = b
            left = right
    return out


def pairwise_grad_hess(predictions, labels, starts, sizes, ideals, base,
                       item_order, divisor, *, dynamic_rank):
    """Compute exact row gradients/Hessians for LightGBM's custom objective."""
    pred = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    if not (len(pred) == len(y) == len(base)):
        raise ValueError('prediction, label, and baseline arrays must align')
    if not np.isfinite(pred).all() or not np.isfinite(base).all():
        raise ValueError('custom objective received non-finite score')
    grad, hess, _, _ = _accumulate(
        y, np.asarray(starts, dtype=np.int64), np.asarray(sizes, dtype=np.int64),
        np.asarray(ideals, dtype=np.float64), base, pred,
        np.asarray(item_order, dtype=np.int64), float(divisor),
        bool(dynamic_rank), True,
    )
    return grad, hess
