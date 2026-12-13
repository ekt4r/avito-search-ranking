"""Row-local Russian stem matching of otherwise-unmatched query words."""
from functools import lru_cache
import re

import nltk
import polars as pl
from nltk.stem.snowball import RussianStemmer

from ranking.baseline import tokenize

FEATURE = 'stem_extra_coverage'
CYRILLIC_WORD = re.compile(r'[а-я]{3,}')
STEMMER = RussianStemmer()


@lru_cache(maxsize=180_000)
def _words(text):
    return frozenset(word for word in tokenize(text or '') if CYRILLIC_WORD.fullmatch(word))


@lru_cache(maxsize=200_000)
def _stem(word):
    return STEMMER.stem(word)


def stem_extra_coverage(query, title):
    query_words = _words(query)
    if not query_words:
        return 0.0
    title_words = _words(title)
    title_stems = {stem for word in title_words if (stem := _stem(word))}
    extra = sum(
        _stem(word) in title_stems
        for word in query_words.difference(title_words)
    )
    return extra / len(query_words)


def stem_extra_features(raw):
    values = [stem_extra_coverage(query, title) for query, title in zip(raw['query'], raw['title'])]
    return pl.DataFrame({FEATURE: pl.Series(values, dtype=pl.Float32)})


def nltk_version():
    return nltk.__version__
