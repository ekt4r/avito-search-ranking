"""Joint #37/#40/#38 item features for experiment 41."""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse

from ranking.last_viewed_item_similarity import ELIGIBLE, FEATURE, feature_values
from ranking.pairwise_query_title import FEATURES, item_features, make_hasher
from ranking.pairwise_query_title_cross import (
    CROSS_FEATURES, CROSS_BATCH_SIZE, cross_item_matrix, make_cross_hasher,
)

JOINT_FEATURES = 2 * FEATURES + 2
LAST_VIEWED_CHUNK_ROWS = 50_000


def last_viewed_features_chunked(rows, corpus, *, max_rows=LAST_VIEWED_CHUNK_ROWS):
    """Compute #38 values by complete-search chunks to bound residual-set RAM."""
    if max_rows < 1:
        raise ValueError('max_rows must be positive')
    if not {'search_id', 'item_id', 'query', 'title', 'user_history_present',
            'user_item_views_7d', 'user_item_hours_since_view'}.issubset(rows.columns):
        raise ValueError('Rows are missing #38 history/text inputs')
    search_ids = rows['search_id'].to_numpy()
    if len(search_ids) > 1 and np.any(search_ids[1:] < search_ids[:-1]):
        raise ValueError('Rows must be sorted by search_id')
    n = rows.height
    values = np.zeros(n, dtype=np.float32)
    eligible = np.zeros(n, dtype=bool)
    if not n:
        return values, eligible
    boundaries = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1, n]
    chunk_start = 0
    previous_boundary = 0
    for boundary in boundaries[1:]:
        if boundary - chunk_start > max_rows and previous_boundary > chunk_start:
            vals, flags = feature_values(rows.slice(chunk_start, previous_boundary - chunk_start), corpus)
            values[chunk_start:previous_boundary] = vals
            eligible[chunk_start:previous_boundary] = flags
            chunk_start = previous_boundary
        previous_boundary = int(boundary)
    if chunk_start < n:
        vals, flags = feature_values(rows.slice(chunk_start, n - chunk_start), corpus)
        values[chunk_start:] = vals
        eligible[chunk_start:] = flags
    return values, eligible


def joint_item_matrix(frame, used_indices, *, base_hasher=None, cross_hasher=None,
                      batch_size=CROSS_BATCH_SIZE):
    """Build base + cross + similarity + eligibility item CSR blocks."""
    used = np.asarray(used_indices, dtype=np.int64)
    if used.ndim != 1 or (len(used) and (used[0] < 0 or used[-1] >= frame.height)):
        raise ValueError('used_indices must be valid row indices in ascending order')
    if len(used) and np.any(used[1:] <= used[:-1]):
        raise ValueError('used_indices must be unique and ascending')
    required = {'query', 'title', FEATURE, ELIGIBLE}
    if not required.issubset(frame.columns):
        raise ValueError(f'Joint item features require columns {sorted(required)}')
    if not len(used):
        return sparse.csr_matrix((0, JOINT_FEATURES), dtype=np.float32), {
            'item_rows': 0, 'base_nnz': 0, 'cross_nnz': 0,
            'scalar_nnz': 0, 'raw_cross_incidence': 0,
        }

    base_hasher = base_hasher or make_hasher()
    cross_hasher = cross_hasher or make_cross_hasher()
    selected = frame[used]
    base_chunks = []
    for start in range(0, selected.height, batch_size):
        batch = selected.slice(start, min(batch_size, selected.height - start))
        base_chunks.append(base_hasher.transform([
            item_features(q, t) for q, t in batch.select('query', 'title').iter_rows()
        ]).tocsr())
    base = sparse.vstack(base_chunks, format='csr') if base_chunks else sparse.csr_matrix(
        (0, FEATURES), dtype=np.float32,
    )
    cross, raw_incidence = cross_item_matrix(
        selected.select('query', 'title'), hasher=cross_hasher, batch_size=batch_size,
    )
    similarity = selected[FEATURE].to_numpy().astype(np.float32, copy=False)
    eligibility = selected[ELIGIBLE].cast(pl.Float32).to_numpy()
    scalar = sparse.csr_matrix(np.column_stack((similarity, eligibility)), dtype=np.float32)
    joint = sparse.hstack((base, cross, scalar), format='csr', dtype=np.float32)
    return joint, {
        'item_rows': int(len(used)), 'base_nnz': int(base.nnz),
        'cross_nnz': int(cross.nnz), 'scalar_nnz': int(scalar.nnz),
        'raw_cross_incidence': int(raw_incidence),
    }


def joint_pairwise_matrix(frame, winners, losers, item_matrix, used_indices):
    """Build symmetric joint differences without altering frozen pair order."""
    winners = np.asarray(winners, dtype=np.int64)
    losers = np.asarray(losers, dtype=np.int64)
    used = np.asarray(used_indices, dtype=np.int64)
    if winners.shape != losers.shape or winners.ndim != 1:
        raise ValueError('winner and loser indices must be aligned vectors')
    if not len(winners):
        return sparse.csr_matrix((0, JOINT_FEATURES), dtype=np.float32), 0
    lookup = np.full(frame.height, -1, dtype=np.int64)
    lookup[used] = np.arange(len(used), dtype=np.int64)
    local_w, local_l = lookup[winners], lookup[losers]
    if np.any(local_w < 0) or np.any(local_l < 0):
        raise ValueError('Every frozen pair endpoint must be present in used_indices')
    difference = item_matrix[local_w] - item_matrix[local_l]
    base_nonzero = np.asarray(difference[:, :FEATURES].getnnz(axis=1)).reshape(-1) > 0
    if not base_nonzero.all():
        raise ValueError('Frozen base-kept pair became zero in joint item matrix')
    return sparse.vstack((difference, -difference), format='csr'), int(base_nonzero.sum())


def predict_joint_standardized(model_state, rows, *, batch_size=25_000):
    """Score joint item features in batches and z-score within search."""
    if model_state is None:
        return np.zeros(rows.height, dtype=np.float64)
    from ranking.pairwise_query_title import query_standardize

    base_hasher, cross_hasher, model = model_state
    margin_parts = []
    for start in range(0, rows.height, batch_size):
        batch = rows.slice(start, min(batch_size, rows.height - start))
        used = np.arange(batch.height, dtype=np.int64)
        features, _ = joint_item_matrix(
            batch, used, base_hasher=base_hasher, cross_hasher=cross_hasher,
        )
        margin_parts.append(model.decision_function(features).astype(np.float64, copy=False))
    margin = np.concatenate(margin_parts) if margin_parts else np.zeros(0, dtype=np.float64)
    return query_standardize(margin, rows['search_id'].to_numpy())
