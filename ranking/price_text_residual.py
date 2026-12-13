"""Cross-fitted text/category price residual for ranking experiment 35."""
from __future__ import annotations

from hashlib import sha256
import gc

import numpy as np
import polars as pl
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from ranking.baseline import TOKEN, tokenize

FEATURE = 'price_text_residual'
HIDDEN = '[скрыто]'
N_FOLDS = 3
HASHING = dict(
    analyzer='char_wb', ngram_range=(3, 5), n_features=2**17,
    alternate_sign=False, norm='l2', dtype=np.float32,
)
RIDGE = dict(alpha=10.0, solver='lsqr', tol=1e-4, max_iter=150, fit_intercept=True)
PREDICT_CHUNK = 50000


def clean_title(value) -> str:
    return (value or '').replace(HIDDEN, ' ').lower().replace('ё', 'е')


def fold_for_item(item_id, n_folds=N_FOLDS) -> int:
    digest = sha256(str(item_id).encode('utf-8')).digest()
    return int.from_bytes(digest, 'big') % n_folds


def _design(vectorizer, encoder, titles, categories, *, fit_encoder=False):
    title_matrix = vectorizer.transform(titles)
    category_matrix = np.asarray(categories, dtype=object).reshape(-1, 1)
    if fit_encoder:
        encoder.fit(category_matrix)
    category_matrix = encoder.transform(category_matrix)
    return hstack((title_matrix, category_matrix), format='csr', dtype=np.float32)


def _finite_positive_prices(raw):
    values = raw['price'].to_numpy().astype(np.float64, copy=False)
    return np.isfinite(values) & (values > 0)


def price_residuals(raw, *, log=print):
    """Return row-aligned residuals and OOF diagnostics.

    Ridge models and the category vocabularies use only canonical, eligible
    day-0 item rows.  Every item is predicted by the model whose training data
    excludes its complete deterministic item-id fold, including repeated IDs
    on later days.
    """
    if raw.height == 0:
        return pl.Series(FEATURE, [], dtype=pl.Float32), {
            'rows': 0, 'eligible_day0_items': 0, 'folds': [],
        }

    required = {'day', 'search_id', 'item_id', 'title', 'category', 'price'}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f'Missing price residual inputs: {sorted(missing)}')
    if not raw.filter(pl.col('day') == 0).height:
        raise ValueError('Price residual requires day-0 training data')
    item_ids = raw['item_id'].to_list()
    item_fold_map = {item_id: fold_for_item(item_id) for item_id in raw['item_id'].unique().to_list()}
    row_folds = np.fromiter((item_fold_map[item_id] for item_id in item_ids),
                            dtype=np.int8, count=raw.height)
    prices = raw['price'].to_numpy().astype(np.float64, copy=False)
    price_ok = np.isfinite(prices) & (prices > 0)
    targets = np.full(raw.height, np.nan, dtype=np.float64)
    targets[price_ok] = np.log1p(prices[price_ok])
    raw_titles = raw['title'].to_list()
    title_ok = np.fromiter(
        (bool(TOKEN.search(clean_title(value))) for value in raw_titles),
        dtype=bool, count=raw.height,
    )
    categories = [str(value) if value is not None else '__MISSING_CATEGORY__'
                  for value in raw['category'].to_list()]

    canonical = (
        pl.DataFrame({
            'row': np.arange(raw.height, dtype=np.int64),
            'day': raw['day'], 'search_id': raw['search_id'],
            'item_id': raw['item_id'],
        })
        .filter(pl.col('day') == 0)
        .sort(['search_id', 'item_id'])
    )
    # Keep the canonical tuple from the first lexicographic search containing
    # an eligible row for each item; filtering eligibility precedes deduping.
    eligible_rows = canonical['row'].to_numpy()
    eligible_rows = eligible_rows[price_ok[eligible_rows] & title_ok[eligible_rows]]
    eligible = pl.DataFrame({
        'row': eligible_rows,
        'item_id': [item_ids[i] for i in eligible_rows],
    }).unique('item_id', maintain_order=True)
    canonical_rows = eligible['row'].to_numpy().astype(np.int64, copy=False)
    canonical_items = eligible['item_id'].to_list()
    canonical_folds = np.fromiter((item_fold_map[item_id] for item_id in canonical_items),
                                  dtype=np.int8, count=len(canonical_items))
    if len(canonical_rows) < N_FOLDS:
        raise ValueError(f'Need at least {N_FOLDS} eligible day-0 items; got {len(canonical_rows)}')

    residual = np.full(raw.height, np.nan, dtype=np.float32)
    oof_prediction = np.full(len(canonical_rows), np.nan, dtype=np.float64)
    vectorizer = HashingVectorizer(**HASHING)
    fold_records = []
    oof_baseline_errors = []
    oof_prediction = np.full(len(canonical_rows), np.nan, dtype=np.float64)
    canonical_position = np.full(raw.height, -1, dtype=np.int64)
    canonical_position[canonical_rows] = np.arange(len(canonical_rows), dtype=np.int64)
    log(f'Price residual: canonical eligible day0 items={len(canonical_rows)}')
    for fold in range(N_FOLDS):
        train_mask = canonical_folds != fold
        heldout_mask = canonical_folds == fold
        train_rows = canonical_rows[train_mask]
        heldout_positions = np.flatnonzero(heldout_mask)
        if not len(train_rows) or not len(heldout_positions):
            raise ValueError(f'Empty train/heldout price fold {fold}')
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float32)
        x_train = _design(
            vectorizer, encoder,
            [clean_title(raw_titles[i]) for i in train_rows],
            [categories[i] for i in train_rows], fit_encoder=True,
        )
        y_train = targets[train_rows]
        if not np.isfinite(y_train).all():
            raise ValueError('Non-finite price label reached Ridge fit')
        model = Ridge(**RIDGE)
        model.fit(x_train, y_train)
        heldout_targets = targets[canonical_rows[heldout_positions]]
        train_median = float(np.median(y_train))
        oof_baseline_errors.extend(np.abs(heldout_targets - train_median).tolist())
        fold_records.append({
            'fold': int(fold), 'train_items': int(len(train_rows)),
            'heldout_items': int(len(heldout_positions)),
            'category_count': int(len(encoder.categories_[0])),
        })

        del x_train, y_train
        gc.collect()
        target_positions = np.flatnonzero(row_folds == fold)
        for start in range(0, len(target_positions), PREDICT_CHUNK):
            positions = target_positions[start:start + PREDICT_CHUNK]
            pred = model.predict(_design(
                vectorizer, encoder,
                [clean_title(raw_titles[i]) for i in positions],
                [categories[i] for i in positions],
            ))
            valid = price_ok[positions] & title_ok[positions]
            values = np.full(len(positions), np.nan, dtype=np.float32)
            values[valid] = (targets[positions[valid]] - pred[valid]).astype(np.float32)
            residual[positions] = values
            canonical_offsets = canonical_position[positions]
            canonical_mask = canonical_offsets >= 0
            if canonical_mask.any():
                oof_prediction[canonical_offsets[canonical_mask]] = pred[canonical_mask]
        log(
            f'Price Ridge fold {fold}: train_items={len(train_rows)}, '
            f'heldout_items={len(heldout_positions)}, predicted_rows={len(target_positions)}'
        )
        del model, encoder
        gc.collect()

    if not np.isfinite(oof_prediction).all():
        raise ValueError('Incomplete/non-finite day0 cross-fit price predictions')
    oof_target = targets[canonical_rows]
    mae = float(np.mean(np.abs(oof_target - oof_prediction)))
    median_mae = float(np.mean(oof_baseline_errors))
    diagnostics = {
        'rows': int(raw.height),
        'eligible_day0_items': int(len(canonical_rows)),
        'finite_residual_rows': int(np.isfinite(residual).sum()),
        'finite_residual_share': float(np.isfinite(residual).mean()),
        'folds': fold_records,
        'day0_oof_mae_log_price': mae,
        'day0_median_baseline_mae_log_price': median_mae,
    }
    log(f'Price residual diagnostic: {diagnostics}')
    return pl.Series(FEATURE, residual, dtype=pl.Float32), diagnostics
