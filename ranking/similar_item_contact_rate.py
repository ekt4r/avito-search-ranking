"""As-of smoothed contact rate for similar listing groups (experiment 36)."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np
import polars as pl

from ranking.baseline import tokenize

FEATURE = 'similar_item_contact_rate'
GROUP_TOKEN = '_contact_group_token'
HIDDEN = '[скрыто]'
SMOOTHING = 20.0
MIN_GROUP_ITEMS = 20


def clean_title(value) -> str:
    return (value or '').replace(HIDDEN, ' ').lower().replace('ё', 'е')


@lru_cache(maxsize=250_000)
def eligible_tokens(title: str) -> frozenset[str]:
    return frozenset(
        token for token in tokenize(title)
        if len(token) >= 2 and any(char.isalpha() for char in token)
    )


def day0_token_document_frequency(raw, *, log=print):
    """Count distinct day-0 item IDs per (category, token), without labels."""
    if not {'day', 'item_id', 'category', 'title'}.issubset(raw.columns):
        raise ValueError('Group mapping requires day, item_id, category, title')
    if not raw.filter(pl.col('day') == 0).height:
        raise ValueError('Group mapping requires day-0 rows')
    day0 = (
        raw.filter(pl.col('day') == 0)
        .select('category', 'item_id', 'title')
        .sort(['category', 'item_id'])
    )
    counts = defaultdict(int)
    last_key = None
    current_tokens = set()
    for category, item_id, title in day0.iter_rows():
        key = (category, item_id) if category is not None and item_id is not None else None
        if key != last_key:
            if last_key is not None:
                for token in current_tokens:
                    counts[(last_key[0], token)] += 1
            last_key = key
            current_tokens = set()
        if key is not None:
            current_tokens.update(eligible_tokens(clean_title(title)))
    if last_key is not None:
        for token in current_tokens:
            counts[(last_key[0], token)] += 1
    log(
        f'Frozen day0 group map: category-token pairs={len(counts)}, '
        f'eligible df>={MIN_GROUP_ITEMS}='
        f'{sum(value >= MIN_GROUP_ITEMS for value in counts.values())}'
    )
    return dict(counts)


def assign_contact_groups(rows, document_frequency):
    """Choose each row's rarest eligible category token; no fallback group."""
    if not {'category', 'title'}.issubset(rows.columns):
        raise ValueError('Group assignment requires category and title')
    cats = rows['category'].to_list()
    titles = rows['title'].to_list()
    token_values = []
    for category, title in zip(cats, titles):
        if category is None:
            token_values.append(None)
            continue
        eligible = [
            (document_frequency[(category, token)], token)
            for token in eligible_tokens(clean_title(title))
            if document_frequency.get((category, token), 0) >= MIN_GROUP_ITEMS
        ]
        token_values.append(min(eligible)[1] if eligible else None)
    return pl.Series(GROUP_TOKEN, token_values, dtype=pl.String)


def attach_contact_groups(raw, document_frequency):
    groups = assign_contact_groups(raw, document_frequency)
    return raw.with_columns(groups)


def _sum_or_zero(frame, column):
    if frame.height == 0:
        return 0
    value = frame.select(pl.col(column).sum()).item()
    return int(value or 0)


def group_contact_rate(rows, history, *, return_diagnostics=False):
    """Score current rows from eligible other-item history only."""
    required = {'item_id', 'category', GROUP_TOKEN}
    if not required.issubset(rows.columns) or not {'item_id', 'category', GROUP_TOKEN, 'target'}.issubset(history.columns):
        raise ValueError('Rows/history are missing item, category, group token, or target')
    if rows.height == 0:
        empty = pl.Series(FEATURE, [], dtype=pl.Float32)
        return (empty, {}) if return_diagnostics else empty
    if history.height == 0:
        empty = pl.Series(FEATURE, np.full(rows.height, np.nan, dtype=np.float32), dtype=pl.Float32)
        diagnostics = {
            'rows': int(rows.height), 'finite': 0, 'cold_with_evidence': 0,
            'category_supported': 0, 'group_supported': 0,
        }
        return (empty, diagnostics) if return_diagnostics else empty

    hist = history.select('item_id', 'category', GROUP_TOKEN, 'target').with_columns(
        (pl.col('target') > 0).cast(pl.Int64).alias('_a'),
        (pl.col('target') == 3).cast(pl.Int64).alias('_c'),
    )
    total_a = _sum_or_zero(hist, '_a')
    total_c = _sum_or_zero(hist, '_c')
    cat = hist.group_by('category').agg(
        pl.col('_a').sum().alias('_cat_a'), pl.col('_c').sum().alias('_cat_c'),
    )
    item_cat = hist.group_by('category', 'item_id').agg(
        pl.col('_a').sum().alias('_item_cat_a'), pl.col('_c').sum().alias('_item_cat_c'),
    )
    item_global = hist.group_by('item_id').agg(
        pl.col('_a').sum().alias('_item_all_a'), pl.col('_c').sum().alias('_item_all_c'),
    )
    group_hist = hist.filter(pl.col(GROUP_TOKEN).is_not_null()).group_by(
        'category', GROUP_TOKEN,
    ).agg(pl.col('_a').sum().alias('_group_a'), pl.col('_c').sum().alias('_group_c'))
    item_group = hist.filter(pl.col(GROUP_TOKEN).is_not_null()).group_by(
        'category', GROUP_TOKEN, 'item_id',
    ).agg(pl.col('_a').sum().alias('_item_group_a'), pl.col('_c').sum().alias('_item_group_c'))

    scored = (
        rows.with_row_index('_row')
        .join(cat, on='category', how='left', maintain_order='left')
        .join(item_cat, on=['category', 'item_id'], how='left', maintain_order='left')
        .join(item_global, on='item_id', how='left', maintain_order='left')
        .join(group_hist, on=['category', GROUP_TOKEN], how='left', maintain_order='left')
        .join(item_group, on=['category', GROUP_TOKEN, 'item_id'], how='left', maintain_order='left')
        .with_columns(
            (pl.lit(total_a) - pl.col('_item_all_a').fill_null(0)).alias('_other_all_a'),
            (pl.lit(total_c) - pl.col('_item_all_c').fill_null(0)).alias('_other_all_c'),
            (pl.col('_cat_a').fill_null(0) - pl.col('_item_cat_a').fill_null(0)).alias('_other_cat_a'),
            (pl.col('_cat_c').fill_null(0) - pl.col('_item_cat_c').fill_null(0)).alias('_other_cat_c'),
            (pl.col('_group_a').fill_null(0) - pl.col('_item_group_a').fill_null(0)).alias('_other_group_a'),
            (pl.col('_group_c').fill_null(0) - pl.col('_item_group_c').fill_null(0)).alias('_other_group_c'),
        )
        .with_columns(
            pl.when(pl.col('_other_all_a') > 0)
            .then(pl.col('_other_all_c') / pl.col('_other_all_a'))
            .otherwise(None).alias('_p0'),
        )
        .with_columns(
            pl.when(pl.col('_p0').is_not_null())
            .then((pl.col('_other_cat_c') + SMOOTHING * pl.col('_p0'))
                  / (pl.col('_other_cat_a') + SMOOTHING))
            .otherwise(None).alias('_pcat'),
        )
        .with_columns(
            pl.when((pl.col(GROUP_TOKEN).is_not_null())
                    & (pl.col('_other_group_a') > 0)
                    & pl.col('_pcat').is_not_null())
            .then((pl.col('_other_group_c') + SMOOTHING * pl.col('_pcat'))
                  / (pl.col('_other_group_a') + SMOOTHING))
            .otherwise(float('nan')).cast(pl.Float32).alias(FEATURE),
        )
        .sort('_row')
    )
    values = scored[FEATURE]
    if return_diagnostics:
        finite = values.is_finite().to_numpy()
        group_supported = scored['_other_group_a'].to_numpy() > 0
        category_supported = scored['_other_cat_a'].to_numpy() > 0
        item_cold = scored['_item_all_a'].is_null().to_numpy()
        diagnostics = {
            'rows': int(rows.height), 'finite': int(finite.sum()),
            'cold_with_evidence': int((finite & item_cold).sum()),
            'category_supported': int(category_supported.sum()),
            'group_supported': int(group_supported.sum()),
        }
        return values, diagnostics
    return values


def add_asof_group_contact_rate(train, past):
    """Attach training features day by day, never using same-day labels."""
    values = np.full(train.height, np.nan, dtype=np.float32)
    indexed = train.with_row_index('_position')
    per_day = {}
    for day in sorted(train['day'].unique().to_list()):
        batch_index = indexed.filter(pl.col('day') == day)
        positions = batch_index['_position'].to_numpy().astype(np.int64, copy=False)
        batch = batch_index.drop('_position')
        history = past.filter(pl.col('day') < day)
        series, diagnostics = group_contact_rate(batch, history, return_diagnostics=True)
        values[positions] = series.to_numpy()
        per_day[int(day)] = diagnostics
    return train.with_columns(pl.Series(FEATURE, values, dtype=pl.Float32)), per_day
