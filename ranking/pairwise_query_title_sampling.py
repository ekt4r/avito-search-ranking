"""Matched uniform and pCTR-hard pair samplers for experiment 39."""
from __future__ import annotations

from hashlib import sha256

import numpy as np
import polars as pl

from ranking.pairwise_query_title import MAX_LOSERS_PER_WINNER, SEED, preference_pairs


def canonicalize_pairs(frame, winners, losers):
    """Sort sampled pairs by (search_id, winner_item_id, loser_item_id)."""
    winners = np.asarray(winners, dtype=np.int64)
    losers = np.asarray(losers, dtype=np.int64)
    if winners.shape != losers.shape or winners.ndim != 1:
        raise ValueError('winner and loser indices must be aligned vectors')
    if not len(winners):
        return winners, losers
    search_ids = frame['search_id'].to_numpy()
    item_ids = frame['item_id'].to_numpy()
    order = np.lexsort((item_ids[losers], item_ids[winners], search_ids[winners]))
    return winners[order], losers[order]


def pair_fingerprint(winners, losers):
    pairs = np.column_stack((winners, losers)).astype('<i8', copy=False)
    return sha256(pairs.tobytes(order='C')).hexdigest()


def _validate_pair_frame(frame):
    required = {'search_id', 'item_id', 'target'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Pair sampling requires columns {sorted(required)}')
    if not {'search_id', 'item_id'}.issubset(frame.columns):
        raise ValueError('Pair sampling requires sorted keys')
    if frame.select(pl.struct('search_id', 'item_id').n_unique()).item() != frame.height:
        raise ValueError('Duplicate (search_id,item_id) keys invalidate pair sampling')


def sample_uniform_pairs(frame, *, max_losers=MAX_LOSERS_PER_WINNER, seed=SEED):
    """Sample as #37 did, then canonicalize order for the paired #39 fit."""
    winners, losers, sampled = preference_pairs(frame, max_losers=max_losers, seed=seed)
    winners, losers = canonicalize_pairs(frame, winners, losers)
    return winners, losers, {
        **sampled,
        'sampler': 'uniform_without_replacement',
        'sha256_sampled_pairs': pair_fingerprint(winners, losers),
    }


def hard_pair_mask(frame, winners, losers, *, hard_losers=2):
    """Return which selected pairs belong to each winner's pCTR-hard prefix."""
    winners = np.asarray(winners, dtype=np.int64)
    losers = np.asarray(losers, dtype=np.int64)
    if winners.shape != losers.shape or winners.ndim != 1:
        raise ValueError('winner and loser indices must be aligned vectors')
    if hard_losers < 0:
        raise ValueError('hard_losers must be non-negative')
    result = np.zeros(len(winners), dtype=bool)
    if not len(winners):
        return result
    labels = frame['target'].to_numpy()
    pctr = frame['pctr'].to_numpy()
    item_ids = frame['item_id'].to_numpy()
    starts = np.r_[0, np.flatnonzero(winners[1:] != winners[:-1]) + 1]
    stops = np.r_[starts[1:], len(winners)]
    for pair_start, pair_stop in zip(starts, stops):
        winner = winners[pair_start]
        pair_indices = np.arange(pair_start, pair_stop)
        selected_losers = losers[pair_indices]
        ranked = selected_losers[np.lexsort((item_ids[selected_losers], -pctr[selected_losers]))]
        hard = set(ranked[:hard_losers].tolist())
        result[pair_indices] = np.isin(selected_losers, list(hard))
    return result


def sample_hard_pairs(frame, *, max_losers=MAX_LOSERS_PER_WINNER, hard_losers=2,
                      seed=SEED):
    """Choose up to two highest-pCTR eligible losers plus up to two residuals.

    When there are at most ``max_losers`` eligible rows, all are used and no
    random draw is made. For larger sets, exactly ``hard_losers`` hard rows
    and the remaining quota from the residual are selected.
    """
    _validate_pair_frame(frame)
    required = {'pctr'}
    if not required.issubset(frame.columns):
        raise ValueError('Hard sampling requires a pctr column')
    if max_losers < 1 or hard_losers < 0 or hard_losers > max_losers:
        raise ValueError('Invalid hard or total loser count')
    search_ids = frame['search_id'].to_numpy()
    item_ids = frame['item_id'].to_numpy()
    labels = frame['target'].to_numpy()
    pctr = frame['pctr'].to_numpy()
    if pctr.dtype != np.float32:
        raise ValueError(f'pctr must retain load() Float32 precision, got {pctr.dtype}')
    if not np.isfinite(pctr).all():
        raise ValueError('pctr values must be finite')
    if len(search_ids) > 1 and np.any(search_ids[1:] < search_ids[:-1]):
        raise ValueError('Rows must be sorted by search_id')
    if len(search_ids) > 1 and np.any(
        (search_ids[1:] == search_ids[:-1]) & (item_ids[1:] < item_ids[:-1])
    ):
        raise ValueError('Rows must be sorted by item_id within each search')
    if not np.isin(labels, [0, 1, 3]).all():
        raise ValueError('Expected ordinal relevance labels in {0, 1, 3}')

    if not len(search_ids):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), {
            'searches': 0, 'winners_with_sampled_losers': 0,
            'sampled_preference_pairs': 0,
            'max_losers_per_winner': int(max_losers), 'seed': int(seed),
            'sampler': 'top_pctr_plus_random_residual',
            'hard_pairs_sampled': 0, 'residual_pairs_sampled': 0,
            'hard_losers_per_winner_max': int(hard_losers),
            'sha256_sampled_pairs': pair_fingerprint([], []),
        }

    boundaries = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1,
                       len(search_ids)]
    rng = np.random.default_rng(seed)
    winners, losers = [], []
    hard_count = residual_count = searched_winners = 0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        local_labels = labels[start:stop]
        for winner in np.flatnonzero(local_labels > 0):
            eligible = np.flatnonzero(local_labels < local_labels[winner])
            if not len(eligible):
                continue
            take = min(max_losers, len(eligible))
            n_hard = min(hard_losers, take)
            ranked = eligible[np.lexsort((item_ids[start + eligible], -pctr[start + eligible]))]
            chosen_hard = ranked[:n_hard]
            # The random draw is from item_id order, independent of pCTR rank.
            residual = np.sort(ranked[n_hard:])
            n_residual = take - n_hard
            if len(eligible) <= max_losers:
                chosen_residual = residual[:n_residual]
            else:
                if len(residual) < n_residual:
                    raise ValueError('Hard residual pool is smaller than the requested sample')
                chosen_residual = rng.choice(residual, size=n_residual, replace=False)
            chosen = np.r_[chosen_hard, chosen_residual].astype(np.int64, copy=False)
            winners.extend([start + int(winner)] * take)
            losers.extend((start + chosen).tolist())
            hard_count += len(chosen_hard)
            residual_count += len(chosen_residual)
            searched_winners += 1

    winners = np.asarray(winners, dtype=np.int64)
    losers = np.asarray(losers, dtype=np.int64)
    winners, losers = canonicalize_pairs(frame, winners, losers)
    return winners, losers, {
        'searches': int(len(boundaries) - 1),
        'winners_with_sampled_losers': int(searched_winners),
        'sampled_preference_pairs': int(len(winners)),
        'max_losers_per_winner': int(max_losers),
        'seed': int(seed),
        'sampler': 'top_pctr_plus_random_residual',
        'hard_pairs_sampled': int(hard_count),
        'residual_pairs_sampled': int(residual_count),
        'hard_losers_per_winner_max': int(hard_losers),
        'sha256_sampled_pairs': pair_fingerprint(winners, losers),
    }
