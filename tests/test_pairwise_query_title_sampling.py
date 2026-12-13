"""Deterministic fixtures for experiment 39's matched pair samplers."""
import numpy as np
import polars as pl

from ranking.pairwise_query_title_sampling import (
    hard_pair_mask, sample_hard_pairs, sample_uniform_pairs,
)


def run():
    # One winner has six eligible rows: top pCTR must be hard, residual draws
    # come from item_id order. The second winner has only three eligible rows,
    # so every loser is retained without an RNG draw.
    frame = pl.DataFrame({
        'search_id': ['a'] * 7 + ['b'] * 5,
        'item_id': [f'a{i}' for i in range(7)] + [f'b{i}' for i in range(5)],
        'target': [3, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0],
        'pctr': np.asarray([
            .01, .20, .40, .30, .10, .90, .80,
            .01, .70, .50, .30, .99,
        ], dtype=np.float32),
    })

    uniform_w, uniform_l, uniform_audit = sample_uniform_pairs(frame, seed=42)
    again_w, again_l, _ = sample_uniform_pairs(frame, seed=42)
    np.testing.assert_array_equal(uniform_w, again_w)
    np.testing.assert_array_equal(uniform_l, again_l)
    keys = list(zip(frame['search_id'].to_list(), frame['item_id'].to_list()))
    assert list(zip(uniform_w.tolist(), uniform_l.tolist())) == sorted(
        zip(uniform_w.tolist(), uniform_l.tolist()),
        key=lambda pair: (keys[pair[0]][0], keys[pair[0]][1], keys[pair[1]][1]),
    )
    assert uniform_audit['sampled_preference_pairs'] == 8

    hard_w, hard_l, hard_audit = sample_hard_pairs(frame, seed=42)
    hard_w2, hard_l2, hard_audit2 = sample_hard_pairs(frame, seed=42)
    np.testing.assert_array_equal(hard_w, hard_w2)
    np.testing.assert_array_equal(hard_l, hard_l2)
    assert hard_audit['sha256_sampled_pairs'] == hard_audit2['sha256_sampled_pairs']
    assert hard_audit['sampled_preference_pairs'] == 8
    assert hard_audit['hard_pairs_sampled'] == 4
    assert hard_audit['residual_pairs_sampled'] == 4
    # For a, a5/a6 are the pCTR winners; for b, all three eligible rows are used.
    item_ids, search_ids = frame['item_id'].to_list(), frame['search_id'].to_list()
    selected = [(search_ids[int(w)], item_ids[int(l)]) for w, l in zip(hard_w, hard_l)]
    assert ('a', 'a5') in selected and ('a', 'a6') in selected
    assert {loser for search, loser in selected if search == 'b'} == {'b1', 'b2', 'b3', 'b4'}
    assert {loser for search, loser in selected if search == 'a' and loser not in {'a5', 'a6'}} == {
        'a1', 'a4',
    }
    mask = hard_pair_mask(frame, hard_w, hard_l)
    assert int(mask.sum()) == hard_audit['hard_pairs_sampled']

    # Equal pCTR is broken by item_id ascending, and <=4 eligible means no draw.
    tied = pl.DataFrame({
        'search_id': ['t'] * 5,
        'item_id': ['w', 'x1', 'x2', 'x3', 'x4'],
        'target': [3, 0, 0, 0, 0],
        'pctr': np.asarray([.0, .5, .5, .5, .5], dtype=np.float32),
    })
    _, tied_l, tied_audit = sample_hard_pairs(tied, seed=42)
    assert tied['item_id'][int(tied_l[0])] == 'x1'
    np.testing.assert_array_equal(tied_l, np.arange(1, 5))
    assert tied_audit['hard_pairs_sampled'] == 2
    assert tied_audit['residual_pairs_sampled'] == 2

    empty = frame.head(0)
    empty_w, empty_l, empty_audit = sample_hard_pairs(empty)
    assert len(empty_w) == len(empty_l) == 0
    assert empty_audit['searches'] == 0
    print('pairwise query/title sampling fixtures passed')


if __name__ == '__main__':
    run()
