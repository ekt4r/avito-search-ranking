"""Similarity to the most recently viewed candidate in a search (#38)."""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from ranking.baseline import tokenize
from ranking.peer_title_similarity import day0_idf_corpus, idf_weight

FEATURE = 'last_viewed_item_similarity'
ELIGIBLE = 'last_viewed_item_similarity_eligible'
HIDDEN = '[скрыто]'


def residual_tokens(query, title):
    q = set(tokenize((query or '').replace(HIDDEN, ' ')))
    t = set(tokenize((title or '').replace(HIDDEN, ' ')))
    return frozenset(t if not q else t - q)


def weighted_jaccard(a, b, corpus):
    union = a | b
    if not union:
        return 0.0
    den = sum(idf_weight(token, corpus) for token in union)
    if den <= 0 or not math.isfinite(den):
        return 0.0
    return sum(idf_weight(token, corpus) for token in a & b) / den


def _known(v):
    return v is not None and str(v) not in ('', 'nan', 'None')


def feature_values(rows, corpus):
    """Return float32 similarities and eligibility flags; rows sorted by search_id,item_id."""
    required = {'search_id', 'item_id', 'query', 'title', 'user_history_present',
                'user_item_views_7d', 'user_item_hours_since_view'}
    if not required.issubset(rows.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(rows.columns))}')
    n = rows.height
    out = np.zeros(n, dtype=np.float32)
    eligible = np.zeros(n, dtype=bool)
    if n == 0:
        return out, eligible
    search = rows['search_id'].to_numpy()
    items = rows['item_id'].to_list()
    if np.any(search[1:] < search[:-1]):
        raise ValueError('Rows must be sorted by search_id')
    starts = np.r_[0, np.flatnonzero(search[1:] != search[:-1]) + 1, n]
    qs = rows['query'].to_list()
    titles = rows['title'].to_list()
    history = rows['user_history_present'].cast(pl.Int8, strict=False).fill_null(0).to_numpy()
    views = rows['user_item_views_7d'].cast(pl.Float64, strict=False).fill_null(0).to_numpy()
    hours = rows['user_item_hours_since_view'].cast(pl.Float64, strict=False).to_numpy()
    residuals = [residual_tokens(q, t) for q, t in zip(qs, titles)]

    for left, right in zip(starts[:-1], starts[1:]):
        anchor_candidates = []
        for i in range(left, right):
            if (history[i] == 1 and np.isfinite(views[i]) and views[i] > 0
                    and _known(items[i]) and np.isfinite(hours[i]) and hours[i] >= 0):
                anchor_candidates.append(i)
        if not anchor_candidates:
            continue
        min_hour = min(float(hours[i]) for i in anchor_candidates)
        winners = [i for i in anchor_candidates if float(hours[i]) == min_hour]
        # A tie between distinct listings makes the anchor ambiguous.
        tied_ids = {str(items[i]) for i in winners}
        if len(tied_ids) != 1:
            continue
        anchor = min(winners, key=lambda i: str(items[i]))
        anchor_tokens = residuals[anchor]
        if not anchor_tokens:
            continue
        for i in range(left, right):
            if i == anchor or str(items[i]) == str(items[anchor]) or not residuals[i]:
                continue
            value = weighted_jaccard(residuals[i], anchor_tokens, corpus)
            out[i] = np.float32(value)
            eligible[i] = True
    return out, eligible


def feature_frame(rows, corpus):
    values, eligible = feature_values(rows, corpus)
    return pl.DataFrame({
        FEATURE: pl.Series(values, dtype=pl.Float32),
        ELIGIBLE: pl.Series(eligible, dtype=pl.Boolean),
    })


__all__ = ['FEATURE', 'ELIGIBLE', 'residual_tokens', 'weighted_jaccard',
           'feature_values', 'feature_frame', 'day0_idf_corpus']
