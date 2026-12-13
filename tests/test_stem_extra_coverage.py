"""Frozen examples for experiment 32's exact stem-coverage numerator."""
import math

import polars as pl

from ranking.stem_extra_coverage import FEATURE, nltk_version, stem_extra_coverage, stem_extra_features


def run():
    assert nltk_version() == '3.9.2'
    cases = [
        ('планшеты', 'планшет samsung', 1.0),
        ('красные телефоны', 'красный телефон', 1.0),
        ('телефон телефоны', 'телефон', .5),  # exact token is excluded from numerator
        ('телефон', 'телефон чехол', 0.0),  # exact matches do not count
        ('iphone 13', 'айфон 13', 0.0),  # non-Cyrillic and numeric tokens are filtered
        ('телефоны телефоны', 'телефон', 1.0),  # query vocabulary is unique
        ('мой iphone abc123', 'твой телефон', 0.0),  # Latin/digit tokens are excluded
        (None, 'телефон', 0.0),
        ('телефоны', None, 0.0),
        ('abc 123 xyz9', 'текст', 0.0),
    ]
    for query, title, expected in cases:
        actual = stem_extra_coverage(query, title)
        assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-7), (query, title, actual, expected)
    raw = pl.DataFrame({'query': ['телефоны', None], 'title': ['телефон', 'телефон']})
    features = stem_extra_features(raw)
    assert features.columns == [FEATURE]
    assert features[FEATURE].to_list() == [1.0, 0.0]
    print('stem_extra_coverage checks passed')


if __name__ == '__main__':
    run()
