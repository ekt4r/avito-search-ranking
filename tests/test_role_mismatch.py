"""Frozen lexical edge cases for experiment 29."""
import polars as pl

from ranking.role_mismatch import FEATURE, role_mismatch, role_mismatch_features


def run():
    cases = [
        ('iphone 13', 'чехол для iphone 13', 1),
        ('iphone', 'чехол для iphone', 1),
        ('чехол iphone', 'чехол iphone', 0),
        ('iphone', 'iphone чехол', 0),
        ('13', 'чехол 13', 0),
        ('на', 'чехол на iphone', 0),
        ('iphone', 'кабель iphone', 1),
        ('кабель iphone', 'кабель для iphone', 0),
        ('apple watch', 'ремешки для apple watch', 1),
        ('iphone', 'защитный чехол iphone', 0),
        (None, 'чехол для iphone', 0),
        ('iphone', None, 0),
    ]
    for query, title, expected in cases:
        actual = role_mismatch(query, title)
        assert actual == expected, (query, title, actual, expected)

    raw = pl.DataFrame({'query': ['iphone', 'iphone'], 'title': ['чехол iphone', 'iphone чехол']})
    features = role_mismatch_features(raw)
    assert features.columns == [FEATURE]
    assert features[FEATURE].dtype == pl.UInt8
    assert features[FEATURE].to_list() == [1, 0]
    print('role_mismatch checks passed')


if __name__ == '__main__':
    run()
