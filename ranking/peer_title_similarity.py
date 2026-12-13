"""IDF-weighted peer-title similarity feature for experiment 34."""
from __future__ import annotations

import heapq
import math

import numpy as np
import polars as pl

from ranking.baseline import tokenize
from ranking.improvements import title_corpus

FEATURE = 'peer_title_similarity'
HIDDEN = '[скрыто]'


def cleaned_tokens(text):
    return frozenset(tokenize((text or '').replace(HIDDEN, ' ')))


def day0_idf_corpus(day0):
    """Freeze the existing title_corpus(day0) sampling/token semantics."""
    df, n = title_corpus(day0)
    return {'n': int(n), 'df': dict(df)}


def idf_weight(token, corpus):
    n = int(corpus['n'])
    df = int(corpus['df'].get(token, 0))
    return math.log1p((n - df + 0.5) / (df + 0.5))


def weighted_jaccard(first, second, corpus):
    union = first | second
    if not union:
        return float('nan')
    intersection = first & second
    numerator = sum(idf_weight(token, corpus) for token in intersection)
    denominator = sum(idf_weight(token, corpus) for token in union)
    if denominator <= 0.0:
        return float('nan')
    return numerator / denominator


def feature_values(raw, corpus, *, neighbors=3):
    if neighbors < 0:
        raise ValueError('neighbors must be nonnegative')
    n_rows = raw.height
    result = np.full(n_rows, np.nan, dtype=np.float32)
    item_ids = raw['item_id'].to_list()
    query_texts = raw['query'].to_list()
    title_texts = raw['title'].to_list()
    pctr = raw['pctr'].to_numpy().astype(np.float64, copy=False)
    search_ids = raw['search_id'].to_numpy()
    if n_rows and np.any(search_ids[1:] < search_ids[:-1]):
        raise ValueError('Rows must be sorted by search_id')
    if raw.select(pl.struct('search_id', 'item_id').n_unique()).item() != n_rows:
        raise ValueError('Duplicate (search_id,item_id) keys invalidate top-four peer shortcut')
    starts = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1, n_rows]

    for left, right in zip(starts[:-1], starts[1:]):
        # Keep token sets only for one search. Unique keys mean top four suffice
        # to retain three eligible peers after excluding the candidate itself.
        queries = [cleaned_tokens(query_texts[i]) for i in range(left, right)]
        remaining = [
            cleaned_tokens(title_texts[i]).difference(queries[offset])
            for offset, i in enumerate(range(left, right))
        ]
        eligible = [
            i for offset, i in enumerate(range(left, right))
            if np.isfinite(pctr[i]) and remaining[offset]
        ]
        top_peers = heapq.nsmallest(
            neighbors + 1, eligible,
            key=lambda i: (-pctr[i], str(item_ids[i])),
        )
        for i in range(left, right):
            local = i - left
            if not queries[local] or not remaining[local] or neighbors == 0:
                continue
            selected = [
                j for j in top_peers if j != i and item_ids[j] != item_ids[i]
            ][:neighbors]
            if not selected:
                continue
            values = [
                weighted_jaccard(remaining[local], remaining[j - left], corpus)
                for j in selected
            ]
            result[i] = np.float32(sum(values) / len(values))
    return result


def peer_title_similarity(raw, corpus, *, neighbors=3):
    return pl.DataFrame({
        FEATURE: pl.Series(feature_values(raw, corpus, neighbors=neighbors), dtype=pl.Float32)
    })
