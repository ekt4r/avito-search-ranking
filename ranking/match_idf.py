"""Query IDF overlap computed only from candidates in the same search."""
from functools import lru_cache

import numpy as np
import polars as pl

from ranking.improvements import tokenize

FEATURE = 'search_idf_query_coverage'


@lru_cache(maxsize=180_000)
def _tokens(text):
    return frozenset(tokenize(text or ''))


def search_idf_overlap(raw):
    """Return one normalized IDF overlap score per row, preserving row order.

    Search rows must be contiguous and have a single query, as they do after
    ``improvements.load`` sorts by (search_id, item_id). Candidate titles are
    counted once each, regardless of repeated words in a title.
    """
    search_ids = raw['search_id'].to_list()
    queries = raw['query'].to_list()
    titles = raw['title'].to_list()
    result = np.zeros(len(search_ids), dtype=np.float32)
    start = 0
    while start < len(search_ids):
        end = start + 1
        while end < len(search_ids) and search_ids[end] == search_ids[start]:
            end += 1

        query_words = _tokens(queries[start])
        if any(_tokens(query) != query_words for query in queries[start + 1:end]):
            raise ValueError(f'Query tokens vary within search_id {search_ids[start]!r}')
        title_words = [_tokens(title) for title in titles[start:end]]
        n = end - start
        df = {word: sum(word in words for words in title_words) for word in query_words}
        weights = {word: np.log((1 + n) / (1 + df[word])) for word in query_words}
        denominator = sum(weights.values())
        if denominator > 0:
            for offset, words in enumerate(title_words):
                result[start + offset] = sum(weights[word] for word in query_words & words) / denominator
        start = end

    return pl.DataFrame({FEATURE: result})
