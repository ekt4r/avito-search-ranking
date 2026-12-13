"""Deterministic target, active-mask, and exposure-weight checks for #30."""
import math

import numpy as np

from ranking.idcg_regression import DISCOUNT, direct_targets


def run():
    labels = np.array([0, 0, 3, 1, 0, 0], dtype=np.float64)
    sizes = np.array([2, 3, 1])  # first group inactive; next two active
    active, y, normalized, weight, idcg = direct_targets(labels, sizes)
    expected_idcg = 3 + 1 / math.log2(3)
    assert idcg[0] == 0
    assert math.isclose(idcg[1], expected_idcg, rel_tol=1e-12)
    assert idcg[2] == 0  # final singleton label is zero
    assert active.tolist() == [False, False, True, True, True, False]
    assert y.tolist() == [3.0, 1.0, 0.0]
    assert math.isclose(normalized[0], 3 / expected_idcg, rel_tol=1e-12)
    assert math.isclose(normalized[1], 1 / expected_idcg, rel_tol=1e-12)
    assert normalized[2] == 0
    assert math.isclose(float(weight.mean()), 1.0, rel_tol=1e-12)
    assert np.allclose(weight, [1.0, 1.0, 1.0])  # only one active group, equal row weights

    # Equal total training weight per active search, including all zero-label rows.
    active2, _, _, weight2, _ = direct_targets(
        [3, 0, 1, 0, 0], [1, 4]
    )
    assert active2.tolist() == [True] * 5
    assert np.allclose(weight2, [2.5, .625, .625, .625, .625])
    assert math.isclose(float(weight2[:1].sum()), float(weight2[1:].sum()), rel_tol=1e-12)

    # Eleven positive rows use only the top ten IDCG discounts.
    active3, _, target3, weight3, idcg3 = direct_targets(np.ones(11), [11])
    assert active3.all() and len(target3) == 11
    expected = float(DISCOUNT.sum())
    assert math.isclose(idcg3[0], expected, rel_tol=1e-12)
    assert np.allclose(target3, 1 / expected)
    assert np.allclose(weight3, 1.0)

    active0, y0, n0, w0, d0 = direct_targets([0, 0], [2])
    assert not active0.any() and len(y0) == len(n0) == len(w0) == 0
    assert d0.tolist() == [0.0]
    print('idcg_regression checks passed')


if __name__ == '__main__':
    run()
