"""Deterministic fixtures for experiment 37 pair construction and scoring."""
import numpy as np
import polars as pl

from ranking.pairwise_query_title import (
    FEATURES, item_features, make_hasher, pairwise_matrix,
    preference_pairs, query_standardize,
)


def run():
    features = item_features('red phone [скрыто]', 'red phone case [скрыто]')
    assert features == {
        'q_in_t:phone': 1.0, 'q_in_t:red': 1.0, 't_only:case': 1.0,
    }
    assert list(features) == sorted(features)
    hasher = make_hasher()
    assert hasher.n_features == FEATURES
    assert hasher.alternate_sign is False
    assert hasher.dtype == np.float32

    frame = pl.DataFrame({
        'search_id': ['a'] * 5 + ['b'] * 7 + ['c'] * 2,
        'item_id': [f'a{i}' for i in range(5)] + [f'b{i}' for i in range(7)] + ['c0', 'c1'],
        'query': ['red phone'] * 14,
        'title': [
            'red phone alpha', 'red beta', 'phone gamma', 'delta', 'epsilon',
            'red phone zeta', 'red eta', 'phone theta', 'iota', 'kappa', 'lambda', 'mu',
            'nu', 'xi',
        ],
        'target': [3, 0, 1, 0, 0, 3, 1, 0, 0, 0, 0, 0, 0, 0],
    })
    winners, losers, diag = preference_pairs(frame)
    again_winners, again_losers, _ = preference_pairs(frame)
    np.testing.assert_array_equal(winners, again_winners)
    np.testing.assert_array_equal(losers, again_losers)
    assert diag['sampled_preference_pairs'] == len(winners) == 15
    assert diag['winners_with_sampled_losers'] == 4
    # Search a's target-3 winner has four eligible losers, all selected without RNG.
    np.testing.assert_array_equal(losers[:4], [1, 2, 3, 4])
    # The sampled symmetric matrix is [winner-loser, loser-winner].
    matrix, skipped, keep = pairwise_matrix(frame, winners, losers, hasher=hasher)
    assert skipped == 0
    assert keep.all()
    assert matrix.shape == (2 * len(winners), FEATURES)
    np.testing.assert_allclose((matrix[:len(winners)] + matrix[len(winners):]).toarray(), 0)
    assert matrix.dtype == np.float32

    duplicate = pl.DataFrame({
        'search_id': ['x', 'x'], 'item_id': ['a', 'b'],
        'query': ['same query', 'same query'], 'title': ['same item', 'same item'],
    })
    empty_matrix, skipped, keep = pairwise_matrix(
        duplicate, np.array([0]), np.array([1]), hasher=hasher,
    )
    assert empty_matrix.shape == (0, FEATURES)
    assert skipped == 1
    assert not keep.any()

    standardized = query_standardize(
        [1.0, 2.0, 3.0, 5.0, 8.0, 4.0, 4.0],
        ['a', 'a', 'a', 'b', 'b', 'c', 'c'],
    )
    np.testing.assert_allclose(standardized[:3], [-np.sqrt(1.5), 0, np.sqrt(1.5)])
    np.testing.assert_allclose(standardized[3:5].mean(), 0, atol=1e-14)
    np.testing.assert_allclose(standardized[3:5].std(ddof=0), 1, atol=1e-14)
    np.testing.assert_array_equal(standardized[5:], [0, 0])
    print('pairwise query/title fixtures passed')


if __name__ == '__main__':
    run()
