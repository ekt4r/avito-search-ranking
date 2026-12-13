"""Cross-token query/title features for the matched experiment 40 ranker."""
from __future__ import annotations

from hashlib import sha256

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher

from ranking.baseline import tokenize
from ranking.pairwise_query_title import FEATURES, HIDDEN

CROSS_FEATURES = FEATURES
CROSS_BATCH_SIZE = 10_000


def item_cross_features(query, title):
    """Return binary q-by-t token interactions except equal-token pairs."""
    query_tokens = set(tokenize((query or '').replace(HIDDEN, ' ')))
    title_tokens = set(tokenize((title or '').replace(HIDDEN, ' ')))
    return {
        f'qx_t:{query_token}|{title_token}': 1.0
        for query_token in sorted(query_tokens)
        for title_token in sorted(title_tokens)
        if query_token != title_token
    }


def make_cross_hasher():
    return FeatureHasher(
        n_features=CROSS_FEATURES, input_type='dict', alternate_sign=False,
        dtype=np.float32,
    )


def cross_item_matrix(rows, *, hasher=None, batch_size=CROSS_BATCH_SIZE):
    """Hash cross interactions in batches; return item CSR and raw key count."""
    if not {'query', 'title'}.issubset(rows.columns):
        raise ValueError('Cross features require query and title')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    hasher = hasher or make_cross_hasher()
    chunks = []
    raw_incidence = 0
    for start in range(0, rows.height, batch_size):
        batch = rows.slice(start, min(batch_size, rows.height - start))
        features = [item_cross_features(q, t) for q, t in batch.select('query', 'title').iter_rows()]
        raw_incidence += sum(len(value) for value in features)
        chunks.append(hasher.transform(features).tocsr())
    matrix = sparse.vstack(chunks, format='csr') if chunks else sparse.csr_matrix(
        (0, CROSS_FEATURES), dtype=np.float32,
    )
    return matrix, int(raw_incidence)


def cross_pairwise_matrix(frame, winners, losers, *, hasher=None, batch_size=CROSS_BATCH_SIZE):
    """Build symmetric cross-feature differences in the supplied pair order.

    Unlike #37 base construction, this does not filter zero cross differences:
    it is called only with pairs retained by the frozen #37 base-zero mask.
    """
    winners = np.asarray(winners, dtype=np.int64)
    losers = np.asarray(losers, dtype=np.int64)
    if winners.shape != losers.shape or winners.ndim != 1:
        raise ValueError('winner and loser indices must be aligned vectors')
    if len(winners) and (min(winners.min(), losers.min()) < 0
                         or max(winners.max(), losers.max()) >= frame.height):
        raise ValueError('Pair indices are outside the frame')
    if not len(winners):
        return sparse.csr_matrix((0, CROSS_FEATURES), dtype=np.float32), {
            'unique_rows': 0, 'raw_cross_incidence_unique_rows': 0,
            'pairs_with_nonzero_cross': 0,
        }
    hasher = hasher or make_cross_hasher()
    used = np.unique(np.r_[winners, losers])
    selected = frame[used].select('query', 'title')
    item_matrix, raw_incidence = cross_item_matrix(
        selected, hasher=hasher, batch_size=batch_size,
    )
    lookup = np.full(frame.height, -1, dtype=np.int64)
    lookup[used] = np.arange(len(used), dtype=np.int64)
    difference = item_matrix[lookup[winners]] - item_matrix[lookup[losers]]
    pair_nonzero = np.asarray(difference.getnnz(axis=1)).reshape(-1) > 0
    symmetric = sparse.vstack((difference, -difference), format='csr')
    return symmetric, {
        'unique_rows': int(len(used)),
        'raw_cross_incidence_unique_rows': int(raw_incidence),
        'pairs_with_nonzero_cross': int(pair_nonzero.sum()),
    }


def canonical_csr_sha256(matrix):
    """Hash a sorted, canonical signed CSR representation without mutating it."""
    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    digest = sha256()
    parts = (
        np.asarray(csr.shape, dtype='<i8'),
        np.asarray(csr.indptr, dtype='<i8'),
        np.asarray(csr.indices, dtype='<i4'),
        np.asarray(csr.data, dtype='<f4'),
    )
    for part in parts:
        digest.update(part.tobytes(order='C'))
    return digest.hexdigest()


def augment_pairwise_matrix(base_matrix, cross_matrix):
    if base_matrix.shape[0] != cross_matrix.shape[0]:
        raise ValueError('Base and cross pairwise matrices need matching rows')
    return sparse.hstack((base_matrix, cross_matrix), format='csr', dtype=np.float32)


def predict_cross_standardized(model_state, rows, *, batch_size=50_000):
    """Predict augmented margins in batches and z-score within search."""
    if model_state is None:
        from ranking.pairwise_query_title import query_standardize
        return np.zeros(rows.height, dtype=np.float64)
    base_hasher, cross_hasher, model = model_state
    from ranking.pairwise_query_title import item_features, query_standardize

    margin_parts = []
    for start in range(0, rows.height, batch_size):
        batch = rows.slice(start, min(batch_size, rows.height - start))
        query_title = batch.select('query', 'title')
        base = base_hasher.transform([
            item_features(q, t) for q, t in query_title.iter_rows()
        ]).tocsr()
        cross, _ = cross_item_matrix(query_title, hasher=cross_hasher)
        features = sparse.hstack((base, cross), format='csr', dtype=np.float32)
        margin_parts.append(model.decision_function(features).astype(np.float64, copy=False))
    margin = np.concatenate(margin_parts) if margin_parts else np.zeros(0, dtype=np.float64)
    return query_standardize(margin, rows['search_id'].to_numpy())
