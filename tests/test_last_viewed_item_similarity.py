"""Fixtures for the sparse last-viewed candidate reranker (#38)."""
import math

import numpy as np
import polars as pl

from ranking.last_viewed_item_similarity import feature_values, residual_tokens, weighted_jaccard


def run():
    corpus = {'n': 100, 'df': {'charger': 4, 'case': 8, 'phone': 12}}
    assert residual_tokens('red phone', 'red phone case') == frozenset({'case'})
    assert residual_tokens('', 'charger case') == frozenset({'charger', 'case'})
    expected = math.log1p((100 - 4 + .5) / (4 + .5))
    assert math.isclose(weighted_jaccard({'charger'}, {'charger'}, corpus), 1.0)
    assert math.isclose(expected, math.log1p((100 - corpus['df']['charger'] + .5)
                                               / (corpus['df']['charger'] + .5)))

    rows = pl.DataFrame({
        'search_id': ['a', 'a', 'a', 'b', 'b', 'c', 'c', 'd', 'd'],
        'item_id': ['a0', 'a1', 'a2', 'b0', 'b1', 'c0', 'c1', 'd0', 'd1'],
        'query': ['red phone', 'red phone', 'red phone', '', '', 'x', 'x', '', ''],
        'title': ['red phone charger', 'red phone charger case', 'red phone case',
                  'charger case', 'case charger', 'x alpha', 'x beta', 'alpha', 'beta'],
        'user_history_present': [1, 0, 0, 1, 1, 1, 0, 1, 1],
        'user_item_views_7d': [1, 0, 0, 1, 1, 1, 0, 1, 1],
        # Deliberately string typed like train CSV; numeric cast determines minimum.
        'user_item_hours_since_view': ['2', None, None, '10', '2', '1', None, '3', '3'],
    })
    scores, eligible = feature_values(rows, corpus)
    assert scores.dtype == np.float32
    # a0 is anchor, both other candidates share one residual token with it.
    assert not eligible[0] and eligible[1] and eligible[2]
    assert scores[1] == np.float32(weighted_jaccard({'charger', 'case'}, {'charger'}, corpus))
    # Numeric hours choose b1 (2), even though lexical sorting would choose "10".
    assert eligible[3] and not eligible[4] and scores[3] == 1.0
    # A disjoint residual is eligible even when its similarity is zero.
    assert not eligible[5] and eligible[6] and scores[6] == 0.0
    # Tied anchors make the whole group ineligible.
    assert not eligible[7] and not eligible[8]
    assert np.count_nonzero(scores[~eligible]) == 0
    print('last-viewed item similarity fixtures passed')


if __name__ == '__main__':
    run()
