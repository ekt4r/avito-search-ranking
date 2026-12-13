"""Independent brute-force and derivative checks for experiment 33's objective."""
import math

import numpy as np

from ranking.pctr_pairwise_objective import (
    fixed_pair_scale, pairwise_grad_hess, pctr_position_baseline,
)


def brute(labels, starts, sizes, ideals, base, current, item_order, divisor, dynamic):
    grad = np.zeros(len(labels), dtype=np.float64)
    hess = np.zeros(len(labels), dtype=np.float64)
    total, count = 0.0, 0
    for g, (start, size) in enumerate(zip(starts, sizes)):
        if ideals[g] <= 0:
            continue
        score = base[start:start + size] + (current[start:start + size] if dynamic else 0)
        order = sorted(range(size), key=lambda k: (-score[k], item_order[start + k]))
        discounts = [1 / math.log2(rank + 2) if rank < 10 else 0.0 for rank in range(size)]
        for a in range(size):
            for b in range(a + 1, size):
                i, j = order[a], order[b]
                if labels[start + i] == labels[start + j]:
                    continue
                dh, dl = discounts[a], discounts[b]
                raw = abs(dh - dl) * abs(labels[start + i] - labels[start + j]) / ideals[g]
                if raw == 0:
                    continue
                total += raw
                count += 1
                high, low = (start + i, start + j) if labels[start + i] > labels[start + j] else (start + j, start + i)
                delta = (base[high] + current[high]) - (base[low] + current[low])
                p = 1 / (1 + math.exp(delta))
                grad[high] -= raw / divisor * p
                grad[low] += raw / divisor * p
                h = raw / divisor * p * (1 - p)
                hess[high] += h
                hess[low] += h
    return total, count, grad, np.maximum(hess, 1e-12)


def run():
    baseline = pctr_position_baseline(
        [0.9, 0.9, float('nan'), 0.1], ['b', 'a', 'd', 'c'], [0], [4]
    )
    # Equal pCTR receives common midrank b; the missing value ranks last.
    np.testing.assert_allclose(baseline, [5 / 6, 5 / 6, 0, 1 / 3])
    # Uneven groups, a singleton, an inactive group, ties, and an 11-row tail.
    sizes = np.array([4, 1, 3, 11], dtype=np.int64)
    starts = np.array([0, 4, 5, 8], dtype=np.int64)
    labels = np.array([3, 1, 0, 0, 2, 0, 1, 0, 0, 1, 3, 0, 2, 0, 1, 0, 3, 0, 1], dtype=float)
    ideals = np.array([3.0, 0.0, 1.0, 4.0])
    base = np.array([.8, .8, .2, .1, .5, .2, .6, .1, .7, .4, .4, .3, .2, .1, .1, 0., 0., -.1, -.2])
    current = np.linspace(-.15, .16, len(labels))
    item_order = np.array([4, 3, 2, 1, 9, 8, 7, 6, 18, 17, 16, 15, 14, 13, 12, 11, 10, 5, 0])
    divisor, pair_count = fixed_pair_scale(labels, starts, sizes, ideals, base, item_order)
    raw_sum, raw_count, _, _ = brute(labels, starts, sizes, ideals, base, np.zeros_like(base), item_order, 1.0, False)
    assert pair_count == raw_count and np.isclose(divisor, raw_sum / raw_count)
    for dynamic in (False, True):
        grad, hess = pairwise_grad_hess(current, labels, starts, sizes, ideals, base,
                                         item_order, divisor, dynamic_rank=dynamic)
        _, _, expected_grad, expected_hess = brute(labels, starts, sizes, ideals,
                                                     base, current, item_order, divisor, dynamic)
        np.testing.assert_allclose(grad, expected_grad, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(hess, expected_hess, atol=1e-12, rtol=1e-12)
        assert np.isfinite(grad).all() and np.isfinite(hess).all() and (hess > 0).all()
    # Finite difference of the exact pairwise logistic loss validates gradient.
    eps = 1e-6
    idx = np.array([0, 1, 2, 8, 10, 16])
    def loss(f):
        total = 0.0
        for g, (start, size) in enumerate(zip(starts, sizes)):
            if ideals[g] <= 0:
                continue
            score = base[start:start + size]
            order = sorted(range(size), key=lambda k: (-score[k], item_order[start + k]))
            disc = [1 / math.log2(k + 2) if k < 10 else 0.0 for k in range(size)]
            for a in range(size):
                for b in range(a + 1, size):
                    i, j = order[a], order[b]
                    yi, yj = labels[start + i], labels[start + j]
                    if yi == yj:
                        continue
                    raw = abs(disc[a] - disc[b]) * abs(yi - yj) / ideals[g]
                    if raw:
                        hi, lo = (start + i, start + j) if yi > yj else (start + j, start + i)
                        diff = (base[hi] + f[hi]) - (base[lo] + f[lo])
                        total += raw / divisor * np.logaddexp(0, -diff)
        return total
    grad, _ = pairwise_grad_hess(current, labels, starts, sizes, ideals, base,
                                  item_order, divisor, dynamic_rank=False)
    for i in idx:
        plus, minus = current.copy(), current.copy()
        plus[i] += eps
        minus[i] -= eps
        numerical = (loss(plus) - loss(minus)) / (2 * eps)
        assert np.isclose(numerical, grad[i], atol=2e-6)
    print('pairwise objective brute-force and gradient checks passed')


if __name__ == '__main__':
    run()
