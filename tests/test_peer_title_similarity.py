"""Direct oracle checks for experiment 34 peer-title similarity."""
import math

import numpy as np
import polars as pl

from ranking.peer_title_similarity import (
    FEATURE, cleaned_tokens, day0_idf_corpus, feature_values, idf_weight,
    weighted_jaccard,
)


def direct_oracle(raw, corpus, neighbors=3):
    out = []
    for i, row in enumerate(raw.iter_rows(named=True)):
        q = cleaned_tokens(row['query'])
        u = cleaned_tokens(row['title']) - q
        if not q or not u:
            out.append(float('nan'))
            continue
        peers = []
        for j, other in enumerate(raw.iter_rows(named=True)):
            if j == i or row['search_id'] != other['search_id'] or row['item_id'] == other['item_id']:
                continue
            pctr = other['pctr']
            uj = cleaned_tokens(other['title']) - cleaned_tokens(other['query'])
            if pctr is None or not np.isfinite(pctr) or not uj:
                continue
            peers.append((float(pctr), str(other['item_id']), uj))
        peers.sort(key=lambda x: (-x[0], x[1]))
        peers = peers[:neighbors]
        if not peers:
            out.append(float('nan'))
            continue
        similarities = []
        for _, _, uj in peers:
            union = u | uj
            inter = u & uj
            similarities.append(
                sum(math.log1p((corpus['n'] - corpus['df'].get(t, 0) + .5)
                               / (corpus['df'].get(t, 0) + .5)) for t in inter)
                / sum(math.log1p((corpus['n'] - corpus['df'].get(t, 0) + .5)
                                 / (corpus['df'].get(t, 0) + .5)) for t in union)
            )
        out.append(sum(similarities) / len(similarities))
    return np.asarray(out, dtype=np.float32)


def run():
    # Existing title_corpus semantics sample sorted day0 row indices [::11].
    day0 = pl.DataFrame({'title': [f'aa aa {i}' for i in range(12)]})
    corpus_sample = day0_idf_corpus(day0)
    assert corpus_sample['n'] == 2
    assert corpus_sample['df'].get('aa') == 2
    assert 'bb' not in corpus_sample['df']

    assert cleaned_tokens('foo[скрыто]bar ёж') == frozenset({'foo', 'bar', 'еж'})
    corpus = {'n': 20, 'df': {'case': 2, 'charger': 5, 'blue': 3, 'cover': 4}}
    assert math.isclose(idf_weight('unseen', corpus), math.log1p(20.5 / .5))
    assert math.isclose(weighted_jaccard({'case'}, {'case', 'charger'}, corpus),
                        idf_weight('case', corpus) / (idf_weight('case', corpus) + idf_weight('charger', corpus)))
    assert weighted_jaccard({'blue'}, {'charger'}, corpus) == 0.0

    raw = pl.DataFrame({
        'search_id': ['s1'] * 6 + ['s2', 's3'],
        'item_id': ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'],
        'query': ['red phone [скрыто]'] * 6 + ['', 'solo'],
        'title': [
            'red phone case [скрыто] case', 'blue phone cover',
            'red charger case', 'red phone', 'red phone extra',
            'red phone screen', 'standalone', 'solo',
        ],
        'pctr': [0.9, 0.8, 0.8, 0.99, None, 0.8, 0.5, 0.5],
    })
    actual = feature_values(raw, corpus)
    expected = direct_oracle(raw, corpus)
    np.testing.assert_allclose(actual, expected, equal_nan=True, atol=1e-7)
    assert np.isnan(actual[3])  # empty residual candidate is ineligible as peer too
    assert actual[1] == 0.0  # eligible, disjoint neighbors are zero, not missing
    assert actual[4] == 0.0  # missing candidate pCTR does not disqualify the candidate row
    assert np.isnan(actual[6])  # empty query is missing
    assert np.isnan(actual[7])  # no eligible peers
    frame = pl.DataFrame({FEATURE: pl.Series(actual, dtype=pl.Float32)})
    assert frame.schema[FEATURE] == pl.Float32
    print('peer-title similarity direct oracle checks passed')


if __name__ == '__main__':
    run()
