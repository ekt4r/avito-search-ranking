"""Detect a narrow accessory-as-product role mismatch in a search result."""
import re

import polars as pl

ACCESSORIES = frozenset({
    'чехол', 'чехлы', 'ремешок', 'ремешки', 'кабель', 'кабели',
    'адаптер', 'адаптеры', 'зарядка', 'зарядки', 'запчасть', 'запчасти',
})
STOPWORDS = frozenset({'для', 'на', 'по', 'от', 'из', 'под', 'без', 'или', 'при', 'над', 'как'})
FEATURE = 'role_mismatch'
TOKEN = re.compile(r'[a-zа-я0-9]+')


def tokens(text):
    return TOKEN.findall((text or '').lower().replace('ё', 'е'))


def role_mismatch(query, title):
    query_tokens = tokens(query)
    title_tokens = tokens(title)
    if not title_tokens or title_tokens[0] not in ACCESSORIES:
        return 0
    if ACCESSORIES.intersection(query_tokens):
        return 0
    for token in set(query_tokens).intersection(title_tokens[1:]):
        has_letter = any('a' <= ch <= 'z' or 'а' <= ch <= 'я' for ch in token)
        if len(token) >= 2 and has_letter and token not in STOPWORDS:
            return 1
    return 0


def role_mismatch_features(raw):
    values = [role_mismatch(query, title) for query, title in zip(raw['query'], raw['title'])]
    return pl.DataFrame({FEATURE: pl.Series(values, dtype=pl.UInt8)})
