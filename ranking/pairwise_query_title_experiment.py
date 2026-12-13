"""Run the matched sparse pairwise query/title reranker against experiment 34."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
import sklearn

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, evaluate, read_controls, require_alignment,
)
from ranking.idcg_poisson import group_data
from ranking.improvements import load
from ranking.pctr_blend import KEYS, SPLITS
from ranking.ranking_followups import score_metrics
from ranking.pairwise_query_title import (
    EPSILON, FEATURES, MAX_LOSERS_PER_WINNER, SEED,
    fit_prepared_pairwise_ranker, make_hasher, pairwise_matrix,
    predict_standardized, preference_pairs,
)

BASELINE_DIR = EXPERIMENTS / '34-peer-title-similarity'
PREVIOUS = EXPERIMENTS / '03-pctr-blend'
RUN_DIR = EXPERIMENTS / '37-pairwise-query-title'
SCORE_A = '34_peer_title_similarity_blend'
VARIANT = '37_pairwise_query_title_blend'
MARGIN = '37_standardized_margin'
MIX_WEIGHT = 0.10
GATES = {
    'mean_ndcg_above_34': 0.3016471509280039,
    'contact_ndcg_at_least_34': 0.37300848391847,
    'gap_ndcg_at_least_34': 0.2969477598798886,
}
LEGACY_GATES = {
    'mean_ndcg_above_26': 0.30154824966988364,
    'contact_ndcg_at_least_20b': 0.37211938186230703,
    'gap_ndcg_at_least_20b': 0.2960029358498475,
}

# Independent full-raw audit from Sol. Pair indices are positions in train.sort(KEYS).
EXPECTED_PAIR_AUDIT = {
    1: {
        'sampled': 52039, 'zero': 1933, 'kept': 50106,
        'sha256_kept_indices': 'b2e090b81d9d172ccfbe7f24f04c0431121e96c1d8491c33e062aa2ff044a9ce',
    },
    2: {
        'sampled': 104831, 'zero': 4132, 'kept': 100699,
        'sha256_kept_indices': '276ecc38b6320ebc833641a953f5c2181c52f3be03ff49979b96b5b244dddeaa',
    },
    3: {
        'sampled': 152086, 'zero': 5820, 'kept': 146266,
        'sha256_kept_indices': '033163319cf9afb099eb3c5fa7dacc85881676244cd2ff4001d1d4587a1de7c9',
    },
    4: {
        'sampled': 198609, 'zero': 7524, 'kept': 191085,
        'sha256_kept_indices': 'b05e97509f0649a6c07ff6e0a2621e1fc43a0f5039df7f570f90ccdd7fcbd2fa',
    },
}


def pair_fingerprint(winners, losers):
    pairs = np.column_stack((winners, losers)).astype('<i8', copy=False)
    return sha256(pairs.tobytes(order='C')).hexdigest()


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def margin_coverage(valid, z_margin):
    search_ids = valid['search_id'].to_numpy()
    starts = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1]
    stops = np.r_[starts[1:], len(search_ids)]
    varying = sum(len(np.unique(z_margin[start:stop])) > 1 for start, stop in zip(starts, stops))
    return {
        'rows': int(len(z_margin)), 'searches': int(len(starts)),
        'varying_searches': int(varying),
        'zero_margin_rows': int(np.count_nonzero(z_margin == 0)),
        'finite': bool(np.isfinite(z_margin).all()),
    }


def preflight_pairs(raw, day, gap):
    cutoff = day - gap
    train = raw.filter(pl.col('day') < cutoff).sort(KEYS)
    winners, losers, sampled = preference_pairs(train, seed=SEED)
    matrix, skipped, keep = pairwise_matrix(train, winners, losers)
    winners, losers = winners[keep], losers[keep]
    audit = {
        'cutoff_day': cutoff,
        'sampled_preference_pairs': int(sampled['sampled_preference_pairs']),
        'zero_difference_pairs_skipped': int(skipped),
        'effective_preference_pairs': int(len(winners)),
        'sha256_kept_indices': pair_fingerprint(winners, losers),
        'symmetric_training_rows': int(matrix.shape[0]),
        'training_nnz': int(matrix.nnz),
    }
    expected = EXPECTED_PAIR_AUDIT[cutoff]
    for key, expected_value in (
        ('sampled_preference_pairs', expected['sampled']),
        ('zero_difference_pairs_skipped', expected['zero']),
        ('effective_preference_pairs', expected['kept']),
        ('sha256_kept_indices', expected['sha256_kept_indices']),
    ):
        if audit[key] != expected_value:
            raise ValueError(
                f'Independent pair oracle mismatch cutoff={cutoff}: '
                f'{key}={audit[key]!r}, expected={expected_value!r}'
            )
    del matrix, train
    return winners, losers, audit


def paired_delta(valid, candidate, baseline, *, contacts=False):
    _, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    selected = np.maximum.reduceat(labels, starts) == 3 if contacts else active
    normalizer = np.where(active, ideal, 1.0)
    return (dcg(candidate) - dcg(baseline))[selected] / normalizer[selected]


def paired_ci(delta, seed=42):
    if not len(delta):
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
    return np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()


def top10_turnover(valid, first_score, second_score):
    groups, starts, _, _, _ = group_data(valid)
    item_ids = valid['item_id'].to_numpy()
    changed = np.zeros(len(groups), dtype=np.float64)
    for g, (start, size) in enumerate(zip(starts, groups)):
        stop = start + size
        first = np.lexsort((item_ids[start:stop], -first_score[start:stop]))[:min(10, size)]
        second = np.lexsort((item_ids[start:stop], -second_score[start:stop]))[:min(10, size)]
        changed[g] = 1 - len(set(first.tolist()) & set(second.tolist())) / max(1, min(10, size))
    return float(changed.mean()) if len(changed) else None


def summarize(records, paired):
    regular = [record['metrics'] for record in records if record['gap'] == 0]
    gap_metrics = next(record['metrics'] for record in records if record['gap'] == 3)
    means = {
        version: {
            metric: float(np.mean([row[version][metric] for row in regular]))
            for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')
        }
        for version in (SCORE_A, VARIANT)
    }
    candidate = means[VARIANT]
    gates = {
        'mean_ndcg_above_34': candidate['ndcg'] > GATES['mean_ndcg_above_34'],
        'contact_ndcg_at_least_34': candidate['contact_ndcg'] >= GATES['contact_ndcg_at_least_34'],
        'gap_ndcg_at_least_34': gap_metrics[VARIANT]['ndcg'] >= GATES['gap_ndcg_at_least_34'],
    }
    legacy = {
        'mean_ndcg_above_26': candidate['ndcg'] > LEGACY_GATES['mean_ndcg_above_26'],
        'contact_ndcg_at_least_20b': candidate['contact_ndcg'] >= LEGACY_GATES['contact_ndcg_at_least_20b'],
        'gap_ndcg_at_least_20b': gap_metrics[VARIANT]['ndcg'] >= LEGACY_GATES['gap_ndcg_at_least_20b'],
    }
    pooled = {name: np.zeros(1000) for name in ('final_vs_34', 'contact_vs_34')}
    splits = [(day, gap) for day, gap in SPLITS if gap == 0]
    for split in splits:
        for name in pooled:
            delta = paired[split][name]
            rng = np.random.default_rng(42 + split[0])
            indices = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
            pooled[name] += delta[indices].mean(axis=1) / len(splits)
    return {
        'mean_days_2_4': means,
        'gap_day_4': gap_metrics,
        'paired_ci95_final_vs_34_regular': np.quantile(pooled['final_vs_34'], [.025, .975]).tolist(),
        'paired_ci95_contact_vs_34_regular': np.quantile(pooled['contact_vs_34'], [.025, .975]).tolist(),
        'gates_vs_34': gates,
        'accepted_vs_34': all(gates.values()),
        'legacy_gates_vs_26_20b': legacy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('DS Bootcamp Classic ML + LLM 27w1'))
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--controls', type=Path, default=BASELINE_DIR)
    parser.add_argument('--output', type=Path, default=RUN_DIR)
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from controls and previous predictions')
    args.output.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    log = (args.output / 'train.log').open('a')
    sys.stdout = Tee(sys.__stdout__, log)
    print(f'Run #37: data={args.data}, output={args.output}', flush=True)
    print('A is archived #34 final score; B = A + 0.10 * within-search z-score margin.', flush=True)

    raw = load(args.data / 'train.csv.gz')
    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], 'v06'),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        '26-lexical-recency-blend': ('26_blend',),
        '27-position-match': ('27_position_match',),
        '34-peer-title-similarity': (SCORE_A,),
    })

    # Complete independent-oracle preflight for all cutoffs before any SGD fit.
    plans, preflight = {}, {}
    for day, gap in SPLITS:
        print(f'Pair oracle preflight day={day} gap={gap}', flush=True)
        winners, losers, audit = preflight_pairs(raw, day, gap)
        plans[day, gap] = winners, losers
        preflight[day, gap] = audit
        print(json.dumps(audit), flush=True)

    records, paired = [], {}
    diagnostics = {
        'sklearn_version': sklearn.__version__,
        'feature_definition': 'binary unique token namespaces q_in_t/q_only/t_only; hidden marker removed',
        'feature_hasher': {
            'n_features': FEATURES, 'input_type': 'dict', 'alternate_sign': False,
            'dtype': 'float32',
        },
        'sampling': {
            'losers_per_positive_winner_max': MAX_LOSERS_PER_WINNER,
            'seed_per_split': SEED,
            'all_eligible_used_when_count_le_max': True,
            'symmetric_rows': True,
            'zero_difference_skipped_after_sampling_without_backfill': True,
        },
        'mix_weight': MIX_WEIGHT,
        'score_normalization': {'within_search': True, 'ddof': 0, 'epsilon': EPSILON,
                                'singleton_or_constant_to_zero': True},
        'preflight_by_split': {},
    }
    metrics_path = args.output / 'metrics.jsonl'
    with metrics_path.open('w') as metrics_log:
        for model_number, (day, gap) in enumerate(SPLITS, 1):
            cutoff = day - gap
            previous = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            controls = pl.read_parquet(args.controls / f'validation-day-{day}-gap-{gap}.parquet')
            require_alignment(controls, previous)
            valid = raw.filter(pl.col('day') == day).sort(KEYS)
            require_alignment(valid, previous)
            archived = controls[SCORE_A].to_numpy().astype(np.float64, copy=False)
            direct = .5 * controls['20_recency'].to_numpy() + .5 * (
                .75 * controls['catboost_34'].to_numpy() + .25 * controls['v06'].to_numpy()
            )
            if not np.array_equal(archived, direct):
                raise ValueError(f'Archived #34 blend replay mismatch day{day}/gap{gap}')

            train = raw.filter(pl.col('day') < cutoff).sort(KEYS)
            winners, losers = plans[day, gap]
            matrix, skipped, keep = pairwise_matrix(train, winners, losers)
            if skipped or not keep.all():
                raise ValueError(f'Pair matrix changed after preflight day{day}/gap{gap}')
            print(
                f'Start SGD fit {model_number}/{len(SPLITS)} day={day} gap={gap} '
                f'pairs={len(winners):,} rows={matrix.shape[0]:,} nnz={matrix.nnz:,}',
                flush=True,
            )
            model, model_diagnostics = fit_prepared_pairwise_ranker(matrix)
            model_state = (make_hasher(), model) if model is not None else None
            z_margin = predict_standardized(model_state, valid)
            score_b = archived + MIX_WEIGHT * z_margin
            if not np.isfinite(score_b).all():
                raise ValueError(f'Non-finite #37 score day{day}/gap{gap}')

            predictions = controls.with_columns(
                pl.Series(MARGIN, z_margin), pl.Series(VARIANT, score_b),
            )
            expected = expected_by_split[day, gap]
            record, _ = evaluate(
                predictions, expected, day, gap, candidate=VARIANT, parents=None,
            )
            final_delta = paired_delta(valid, score_b, archived)
            contact_delta = paired_delta(valid, score_b, archived, contacts=True)
            record.update({
                'cutoff_day': cutoff,
                'pair_preflight': preflight[day, gap],
                'effective_preference_pairs': int(len(winners)),
                'margin_coverage': margin_coverage(valid, z_margin),
                'paired_final_vs_34': {
                    'mean_ndcg_delta': float(final_delta.mean()),
                    'ci95': paired_ci(final_delta), 'active_searches': int(len(final_delta)),
                },
                'paired_contact_vs_34': {
                    'mean_contact_ndcg_delta': float(contact_delta.mean()),
                    'ci95': paired_ci(contact_delta), 'contact_searches': int(len(contact_delta)),
                },
                'top10_turnover_vs_34': top10_turnover(valid, archived, score_b),
            })
            records.append(record)
            paired[day, gap] = {
                'final_vs_34': final_delta,
                'contact_vs_34': contact_delta,
            }
            diagnostics['preflight_by_split'][f'day{day}_gap{gap}'] = preflight[day, gap]
            diagnostics.setdefault('model_by_split', {})[f'day{day}_gap{gap}'] = model_diagnostics
            predictions.write_parquet(args.output / f'validation-day-{day}-gap-{gap}.parquet')
            line = json.dumps(record)
            metrics_log.write(line + '\n')
            metrics_log.flush()
            print(line, flush=True)
            del matrix, train, model_state, model

    summary = summarize(records, paired)
    diagnostics['gates_vs_34'] = summary['gates_vs_34']
    diagnostics['accepted_vs_34'] = summary['accepted_vs_34']
    (args.output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    sys.stdout = original_stdout
    log.close()


if __name__ == '__main__':
    main()
