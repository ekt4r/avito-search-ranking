"""Sparse query/title pairwise linear ranker for experiment 37."""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from ranking.baseline import tokenize

FEATURES = 2 ** 18
MAX_LOSERS_PER_WINNER = 4
SEED = 42
EPSILON = 1e-8
HIDDEN = '[скрыто]'


def item_features(query, title):
    """Return binary, prefixed query/title token features in stable key order."""
    query_tokens = set(tokenize((query or '').replace(HIDDEN, ' ')))
    title_tokens = set(tokenize((title or '').replace(HIDDEN, ' ')))
    values = {}
    for token in sorted(query_tokens & title_tokens):
        values[f'q_in_t:{token}'] = 1.0
    for token in sorted(query_tokens - title_tokens):
        values[f'q_only:{token}'] = 1.0
    for token in sorted(title_tokens - query_tokens):
        values[f't_only:{token}'] = 1.0
    return values


def make_hasher():
    return FeatureHasher(
        n_features=FEATURES, input_type='dict', alternate_sign=False,
        dtype=np.float32,
    )


def preference_pairs(frame, *, max_losers=MAX_LOSERS_PER_WINNER, seed=SEED):
    """Sample deterministic winner/lower-target pairs independently per search."""
    required = {'search_id', 'item_id', 'target'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Pair sampling requires columns {sorted(required)}')
    if max_losers < 1:
        raise ValueError('max_losers must be positive')
    search_ids = frame['search_id'].to_numpy()
    item_ids = frame['item_id'].to_numpy()
    labels = frame['target'].to_numpy()
    if len(search_ids) > 1 and np.any(search_ids[1:] < search_ids[:-1]):
        raise ValueError('Rows must be sorted by search_id')
    if frame.select(pl.struct('search_id', 'item_id').n_unique()).item() != frame.height:
        raise ValueError('Duplicate (search_id,item_id) keys invalidate pair sampling')
    if not np.isin(labels, [0, 1, 3]).all():
        raise ValueError('Expected ordinal relevance labels in {0, 1, 3}')
    if not len(search_ids):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), {
            'searches': 0, 'winners_with_sampled_losers': 0,
            'sampled_preference_pairs': 0,
            'max_losers_per_winner': int(max_losers), 'seed': int(seed),
        }

    boundaries = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1,
                       len(search_ids)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop - start > 1 and np.any(item_ids[start + 1:stop] < item_ids[start:stop - 1]):
            raise ValueError('Rows must be sorted by item_id within each search')
    rng = np.random.default_rng(seed)
    winners, losers = [], []
    searched = sampled_winners = 0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        searched += 1
        local_labels = labels[start:stop]
        for winner in np.flatnonzero(local_labels > 0):
            eligible = np.flatnonzero(local_labels < local_labels[winner])
            if not len(eligible):
                continue
            take = min(max_losers, len(eligible))
            if take == len(eligible):
                selected = eligible
            else:
                selected = rng.choice(eligible, size=take, replace=False)
            winners.extend([start + int(winner)] * take)
            losers.extend((start + selected).astype(np.int64).tolist())
            sampled_winners += 1
    return np.asarray(winners, dtype=np.int64), np.asarray(losers, dtype=np.int64), {
        'searches': int(searched), 'winners_with_sampled_losers': int(sampled_winners),
        'sampled_preference_pairs': int(len(winners)),
        'max_losers_per_winner': int(max_losers), 'seed': int(seed),
    }


def pairwise_matrix(frame, winners, losers, *, hasher=None):
    """Build symmetric sparse (x_winner-x_loser, x_loser-x_winner) rows."""
    winners = np.asarray(winners, dtype=np.int64)
    losers = np.asarray(losers, dtype=np.int64)
    if winners.shape != losers.shape or winners.ndim != 1:
        raise ValueError('winner and loser indices must be aligned vectors')
    if len(winners) and (min(winners.min(), losers.min()) < 0
                         or max(winners.max(), losers.max()) >= frame.height):
        raise ValueError('Pair indices are outside the frame')
    if not {'query', 'title'}.issubset(frame.columns):
        raise ValueError('Pair features require query and title')
    if not len(winners):
        return sparse.csr_matrix((0, FEATURES), dtype=np.float32), 0, np.zeros(0, dtype=bool)
    hasher = hasher or make_hasher()
    used = np.unique(np.r_[winners, losers])
    selected = frame[used].select('query', 'title')
    rows = [item_features(q, t) for q, t in selected.iter_rows()]
    item_matrix = hasher.transform(rows).tocsr()
    lookup = np.full(frame.height, -1, dtype=np.int64)
    lookup[used] = np.arange(len(used), dtype=np.int64)
    difference = item_matrix[lookup[winners]] - item_matrix[lookup[losers]]
    nonzero = np.asarray(difference.getnnz(axis=1)).reshape(-1) > 0
    skipped_zero = int((~nonzero).sum())
    difference = difference[nonzero]
    return sparse.vstack((difference, -difference), format='csr'), skipped_zero, nonzero


def prepare_pairwise_training(train, *, max_losers=MAX_LOSERS_PER_WINNER, seed=SEED):
    winners, losers, diagnostics = preference_pairs(
        train, max_losers=max_losers, seed=seed,
    )
    if not len(winners):
        diagnostics.update({
            'zero_difference_pairs_skipped': 0,
            'effective_preference_pairs': 0,
            'symmetric_training_rows': 0,
            'training_nnz': 0,
            'hasher': {
                'n_features': FEATURES, 'input_type': 'dict', 'alternate_sign': False,
                'dtype': 'float32',
            },
        })
        return sparse.csr_matrix((0, FEATURES), dtype=np.float32), winners, losers, diagnostics
    hasher = make_hasher()
    matrix, skipped_zero, keep = pairwise_matrix(train, winners, losers, hasher=hasher)
    winners = winners[keep]
    losers = losers[keep]
    kept_pairs = matrix.shape[0] // 2
    diagnostics['zero_difference_pairs_skipped'] = skipped_zero
    diagnostics['effective_preference_pairs'] = int(kept_pairs)
    diagnostics['symmetric_training_rows'] = int(matrix.shape[0])
    diagnostics['training_nnz'] = int(matrix.nnz)
    diagnostics['hasher'] = {
        'n_features': FEATURES, 'input_type': 'dict', 'alternate_sign': False,
        'dtype': 'float32',
    }
    return matrix, winners, losers, diagnostics


def fit_prepared_pairwise_ranker(matrix):
    kept_pairs = matrix.shape[0] // 2
    if not kept_pairs:
        return None, {
            'sgd_classifier': {
                'loss': 'log_loss', 'penalty': 'l2', 'alpha': 1e-4,
                'fit_intercept': False, 'random_state': SEED, 'max_iter': 20,
                'tol': None, 'shuffle': True, 'class_weight': None,
            },
        }
    labels = np.r_[np.ones(kept_pairs, dtype=np.int8),
                   np.zeros(kept_pairs, dtype=np.int8)]
    model = SGDClassifier(
        loss='log_loss', penalty='l2', alpha=1e-4, fit_intercept=False,
        random_state=SEED, max_iter=20, tol=None, shuffle=True,
        class_weight=None,
    )
    model.fit(matrix, labels)
    return model, {
        'sgd_classifier': {
            'loss': 'log_loss', 'penalty': 'l2', 'alpha': 1e-4,
            'fit_intercept': False, 'random_state': SEED, 'max_iter': 20,
            'tol': None, 'shuffle': True, 'class_weight': None,
            'other_defaults': model.get_params(deep=False),
        },
    }


def query_standardize(margins, search_ids, *, epsilon=EPSILON):
    """Z-score margins within each contiguous search, using population std."""
    margins = np.asarray(margins, dtype=np.float64)
    search_ids = np.asarray(search_ids)
    if margins.ndim != 1 or search_ids.ndim != 1 or len(margins) != len(search_ids):
        raise ValueError('Margins and search IDs must be aligned 1-D arrays')
    if not np.isfinite(margins).all():
        raise ValueError('Margins must be finite before query standardization')
    if len(search_ids) > 1 and np.any(search_ids[1:] < search_ids[:-1]):
        raise ValueError('Rows must be sorted by search_id')
    out = np.zeros(len(margins), dtype=np.float64)
    if not len(margins):
        return out
    starts = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1]
    stops = np.r_[starts[1:], len(margins)]
    for start, stop in zip(starts, stops):
        values = margins[start:stop]
        mean = float(values.mean(dtype=np.float64))
        std = float(values.std(dtype=np.float64, ddof=0))
        if np.isfinite(std) and std > epsilon:
            out[start:stop] = (values - mean) / std
    if not np.isfinite(out).all():
        raise ValueError('Query-standardized margins contain non-finite values')
    return out


def predict_standardized(model_state, rows):
    if model_state is None:
        return np.zeros(rows.height, dtype=np.float64)
    hasher, model = model_state
    query_title = rows.select('query', 'title')
    margin_parts = []
    batch_size = 50_000
    for start in range(0, rows.height, batch_size):
        batch = query_title.slice(start, min(batch_size, rows.height - start))
        features = hasher.transform(
            [item_features(q, t) for q, t in batch.iter_rows()]
        )
        margin_parts.append(model.decision_function(features).astype(np.float64, copy=False))
    margin = np.concatenate(margin_parts) if margin_parts else np.zeros(0, dtype=np.float64)
    return query_standardize(margin, rows['search_id'].to_numpy())
