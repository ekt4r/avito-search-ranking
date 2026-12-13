"""Small deterministic checks for search-local IDF query coverage."""
import math

import polars as pl

from ranking.match_idf import FEATURE, search_idf_overlap


def run():
    raw = pl.DataFrame({
        'search_id': ['a', 'a', 'a', 'b', 'c', 'd'],
        'query': ['aa bb aa cc', 'aa bb aa cc', 'aa bb aa cc', 'aa', None, 'xx'],
        'title': ['aa aa', 'bb', None, 'aa', 'aa', 'yy'],
    })
    actual = search_idf_overlap(raw)[FEATURE].to_list()
    denominator = math.log(4) + math.log(2) + math.log(2)
    assert math.isclose(actual[0], math.log(2) / denominator, rel_tol=1e-6)
    assert math.isclose(actual[1], math.log(2) / denominator, rel_tol=1e-6)
    assert actual[2] == 0.0  # null title still contributes to n, but has no matches
    assert actual[3] == 0.0  # singleton: all its query-token IDF weight is zero
    assert actual[4] == 0.0  # null query
    assert actual[5] == 0.0  # valid denominator, no title overlap

    reordered = pl.DataFrame({
        'search_id': ['a', 'a', 'a'],
        'query': ['aa bb aa cc'] * 3,
        'title': ['bb', None, 'aa aa'],
    })
    reordered_scores = search_idf_overlap(reordered)[FEATURE].to_list()
    assert math.isclose(reordered_scores[0], actual[1], rel_tol=1e-6)
    assert reordered_scores[1] == actual[2]
    assert math.isclose(reordered_scores[2], actual[0], rel_tol=1e-6)

    all_common = pl.DataFrame({
        'search_id': ['e', 'e'], 'query': ['aa bb', 'aa bb'],
        'title': ['aa bb', 'aa aa bb'],
    })
    assert search_idf_overlap(all_common)[FEATURE].to_list() == [0.0, 0.0]
    print('match_idf checks passed')


if __name__ == '__main__':
    run()
