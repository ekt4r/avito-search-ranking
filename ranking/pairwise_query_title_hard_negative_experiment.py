"""Matched uniform versus pCTR-hard pair sampling for experiment 39."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
import sklearn

from ranking.improvements import load
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pairwise_query_title import (
    EPSILON, FEATURES, MAX_LOSERS_PER_WINNER, SEED,
    fit_prepared_pairwise_ranker, make_hasher, pairwise_matrix,
    predict_standardized,
)
from ranking.pairwise_query_title_experiment import (
    BASELINE_DIR, MARGIN as ARCHIVE_MARGIN, MIX_WEIGHT,
    RUN_DIR as ARCHIVE_DIR, SCORE_A, VARIANT as ARCHIVE_VARIANT,
    margin_coverage, paired_ci, paired_delta, read_controls, top10_turnover,
)
from ranking.ranking_followups import score_metrics
from ranking.pairwise_query_title_sampling import (
    hard_pair_mask, pair_fingerprint, sample_hard_pairs, sample_uniform_pairs,
)

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'
RUN_DIR = EXPERIMENTS / '39-pairwise-hard-negative'
PREVIOUS = ARCHIVE_DIR
HARD_SCORE = '39_hard_pairwise_blend'
UNIFORM_SCORE = '39_uniform_pairwise_blend'
HARD_MARGIN = '39_hard_z_margin'
UNIFORM_MARGIN = '39_uniform_z_margin'
ORACLE_PATH = Path(__file__).with_name('fixtures') / 'pairwise_query_title_hard_negative_experiment.json'
EXPECTED = {(row['day'], row['gap'], row['strategy']): row
            for row in json.loads(ORACLE_PATH.read_text(encoding='utf-8'))}
ARCHIVE_GATES = {
    'mean_ndcg': 0.3021523853641255,
    'mean_contact_ndcg': 0.3750023526811967,
    'gap3_ndcg': 0.29708671145690374,
}


def sha256_bytes(value):
    return sha256(value).hexdigest()


def kept_target_fingerprint(train, winners, losers):
    labels = train['target'].to_numpy()
    values = np.column_stack((labels[winners], labels[losers])).astype('i1', copy=False)
    return sha256_bytes(values.tobytes(order='C'))


def label_vector_fingerprint(n_pairs):
    labels = np.repeat(np.asarray([1, 0], dtype='i1'), n_pairs)
    return sha256_bytes(labels.tobytes(order='C'))


def preflight_one(train, day, gap, strategy, *, seed=SEED):
    if strategy == 'uniform':
        winners, losers, sampled = sample_uniform_pairs(train, seed=seed)
        sampled_hard = np.zeros(len(winners), dtype=bool)
    elif strategy == 'hard':
        winners, losers, sampled = sample_hard_pairs(train, seed=seed)
        sampled_hard = hard_pair_mask(train, winners, losers)
    else:
        raise ValueError(f'Unknown pair strategy {strategy!r}')

    matrix, skipped, keep = pairwise_matrix(train, winners, losers)
    kept_winners, kept_losers = winners[keep], losers[keep]
    kept_hard = sampled_hard[keep]
    audit = {
        'day': int(day), 'gap': int(gap), 'strategy': strategy,
        'train_rows': int(train.height),
        'sampled': int(len(winners)),
        'hard_sampled': int(sampled_hard.sum()),
        'residual_sampled': int(len(winners) - sampled_hard.sum()),
        'zero': int(skipped),
        'kept': int(len(kept_winners)),
        'hard_kept': int(kept_hard.sum()),
        'residual_kept': int(len(kept_winners) - kept_hard.sum()),
        'training_rows': int(matrix.shape[0]),
        'training_nnz': int(matrix.nnz),
        'sha256_sampled_indices': pair_fingerprint(winners, losers),
        'sha256_kept_indices': pair_fingerprint(kept_winners, kept_losers),
        'sha256_kept_target_pairs': kept_target_fingerprint(
            train, kept_winners, kept_losers,
        ),
        'sha256_symmetric_label_vector': label_vector_fingerprint(len(kept_winners)),
        'sha256_hard_sampled_indices': pair_fingerprint(
            winners[sampled_hard], losers[sampled_hard],
        ),
        'sampling': sampled,
    }
    return winners, losers, sampled_hard, keep, matrix, audit


def verify_oracle(audit):
    expected = EXPECTED[audit['day'], audit['gap'], audit['strategy']]
    checked = (
        'train_rows', 'sampled', 'hard_sampled', 'residual_sampled', 'zero',
        'kept', 'hard_kept', 'residual_kept', 'training_rows', 'training_nnz',
        'sha256_sampled_indices', 'sha256_kept_indices',
        'sha256_kept_target_pairs', 'sha256_symmetric_label_vector',
        'sha256_hard_sampled_indices',
    )
    for key in checked:
        if audit[key] != expected[key]:
            raise ValueError(
                f'Independent #39 oracle mismatch {audit["strategy"]} '
                f'day={audit["day"]} gap={audit["gap"]}: '
                f'{key}={audit[key]!r}, expected={expected[key]!r}'
            )


def verify_seed43(train, day, gap, strategy):
    if strategy == 'uniform':
        winners, losers, _ = sample_uniform_pairs(train, seed=43)
    else:
        winners, losers, _ = sample_hard_pairs(train, seed=43)
    expected = EXPECTED[day, gap, strategy]['seed43_sha256_sampled_indices']
    actual = pair_fingerprint(winners, losers)
    if actual != expected:
        raise ValueError(
            f'Seed 43 sampler oracle mismatch {strategy} day={day} gap={gap}: '
            f'{actual} != {expected}'
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('DS Bootcamp Classic ML + LLM 27w1'))
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--controls', type=Path, default=BASELINE_DIR)
    parser.add_argument('--output', type=Path, default=RUN_DIR)
    parser.add_argument('--fit', action='store_true',
                        help='Fit the eight pre-registered SGD models after oracle preflight')
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve(), ARCHIVE_DIR.resolve()):
        parser.error('Output directory must differ from archived #37 and #34 controls')
    if not args.fit:
        print('Preflight only; pass --fit to run the eight registered SGD fits.', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)

    raw = load(args.data / 'train.csv.gz')
    if raw['pctr'].dtype != pl.Float32:
        raise ValueError(f'load() pctr precision changed: {raw["pctr"].dtype}')
    expected_metrics = read_controls({'34-peer-title-similarity': (SCORE_A,)})

    archive_metrics = {}
    with (args.previous / 'metrics.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            archive_metrics[row['day'], row['gap']] = row['metrics'][ARCHIVE_VARIANT]

    # Validate all archived/control predictions before any model can be fit.
    split_inputs = {}
    for day, gap in SPLITS:
        previous = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
        controls = pl.read_parquet(args.controls / f'validation-day-{day}-gap-{gap}.parquet')
        valid = raw.filter(pl.col('day') == day).sort(KEYS)
        if not controls.select(KEYS + ['target']).equals(previous.select(KEYS + ['target'])):
            raise ValueError(f'Archive/control alignment mismatch day={day} gap={gap}')
        if not valid.select(KEYS + ['target']).equals(controls.select(KEYS + ['target'])):
            raise ValueError(f'Validation key/target mismatch day={day} gap={gap}')
        score34 = controls[SCORE_A].to_numpy().astype(np.float64, copy=False)
        archived37 = previous[ARCHIVE_VARIANT].to_numpy().astype(np.float64, copy=False)
        archived_margin = previous[ARCHIVE_MARGIN].to_numpy().astype(np.float64, copy=False)
        if not np.array_equal(archived37, score34 + MIX_WEIGHT * archived_margin):
            raise ValueError(f'Archived #37 score replay mismatch day={day} gap={gap}')
        measured, _ = score_metrics(
            previous, {SCORE_A: score34, ARCHIVE_VARIANT: archived37}, {}, reference=SCORE_A,
        )
        for version in (SCORE_A, ARCHIVE_VARIANT):
            expected_ndcg = (
                expected_metrics[day, gap][SCORE_A]
                if version == SCORE_A else archive_metrics[day, gap]['ndcg']
            )
            if not np.isclose(measured[version]['ndcg'], expected_ndcg, atol=1e-8, rtol=0):
                raise ValueError(
                    f'Archived metric replay mismatch {version} day={day} gap={gap}: '
                    f'{measured[version]["ndcg"]} != {expected_ndcg}'
                )
        split_inputs[day, gap] = (
            previous, controls, valid, score34, archived37, archived_margin,
        )

    plans, preflight = {}, {}
    for day, gap in SPLITS:
        cutoff = day - gap
        train = raw.filter(pl.col('day') < cutoff).sort(KEYS)
        plans[day, gap] = {}
        for strategy in ('uniform', 'hard'):
            print(f'Pair oracle preflight {strategy} day={day} gap={gap}', flush=True)
            prepared = preflight_one(train, day, gap, strategy)
            winners, losers, hard_mask, keep, matrix, audit = prepared
            verify_oracle(audit)
            verify_seed43(train, day, gap, strategy)
            plans[day, gap][strategy] = (winners[keep], losers[keep], hard_mask[keep])
            preflight[day, gap, strategy] = audit
            print(json.dumps(audit, sort_keys=True), flush=True)
            del matrix
        del train

    if not args.fit:
        (args.output / 'preflight.json').write_text(
            json.dumps([preflight[key] for key in sorted(preflight)], indent=2) + '\n',
            encoding='utf-8',
        )
        print('All eight pair plans matched the independent oracle; no fits run.', flush=True)
        return

    records, paired = [], {}
    diagnostics = {
        'sklearn_version': sklearn.__version__,
        'sampler_protocol': {
            'uniform': 'experiment-37 uniform sampling; pair order canonicalized',
            'hard': 'top 2 lower-target pCTR losers plus up to 2 random residuals',
            'pctr_dtype': 'float32 from improvements.load',
            'pctr_tie_break': 'item_id ascending',
            'residual_rng_order': 'item_id ascending before default_rng(42).choice',
            'seed_per_split': SEED,
            'pair_row_order': '(search_id,winner_item_id,loser_item_id)',
            'zero_difference': 'skip after sampling without backfill',
        },
        'feature_hasher': {
            'n_features': FEATURES, 'input_type': 'dict', 'alternate_sign': False,
            'dtype': 'float32',
        },
        'mix_weight': MIX_WEIGHT,
        'score_normalization': {'within_search': True, 'ddof': 0, 'epsilon': EPSILON,
                                'singleton_or_constant_to_zero': True},
        'preflight_by_split': {},
        'model_by_split': {},
    }
    with (args.output / 'metrics.jsonl').open('w', encoding='utf-8') as metrics_log:
        for day, gap in SPLITS:
            previous, controls, valid, score34, archived37, archived_margin = split_inputs[day, gap]
            train = raw.filter(pl.col('day') < day - gap).sort(KEYS)

            split_scores = {'archived_37': archived37}
            split_margins = {}
            for strategy, column, margin_column in (
                ('uniform', UNIFORM_SCORE, UNIFORM_MARGIN),
                ('hard', HARD_SCORE, HARD_MARGIN),
            ):
                winners, losers, hard_mask = plans[day, gap][strategy]
                matrix, skipped, keep = pairwise_matrix(train, winners, losers)
                if skipped or not keep.all():
                    raise ValueError(f'Pair matrix changed after preflight {strategy} day={day} gap={gap}')
                audit = preflight[day, gap, strategy]
                if (matrix.shape[0] != audit['training_rows']
                        or matrix.nnz != audit['training_nnz']
                        or pair_fingerprint(winners, losers) != audit['sha256_kept_indices']):
                    raise ValueError(f'Rebuilt pair fingerprint mismatch {strategy} day={day} gap={gap}')
                print(
                    f'Start SGD fit {strategy} day={day} gap={gap} '
                    f'pairs={len(winners):,} rows={matrix.shape[0]:,} nnz={matrix.nnz:,}',
                    flush=True,
                )
                model, model_info = fit_prepared_pairwise_ranker(matrix)
                model_state = (make_hasher(), model) if model is not None else None
                z_margin = predict_standardized(model_state, valid)
                score = score34 + MIX_WEIGHT * z_margin
                if not np.isfinite(score).all():
                    raise ValueError(f'Non-finite {strategy} score day={day} gap={gap}')
                split_scores[strategy] = score
                split_margins[strategy] = z_margin
                diagnostics['model_by_split'][f'day{day}_gap{gap}_{strategy}'] = model_info
                diagnostics['preflight_by_split'][f'day{day}_gap{gap}_{strategy}'] = preflight[
                    day, gap, strategy
                ]
                del matrix, model_state, model

            prediction = controls.with_columns(
                pl.Series(ARCHIVE_MARGIN, archived_margin),
                pl.Series(ARCHIVE_VARIANT, archived37),
                pl.Series(UNIFORM_MARGIN, split_margins['uniform']),
                pl.Series(HARD_MARGIN, split_margins['hard']),
                pl.Series(UNIFORM_SCORE, split_scores['uniform']),
                pl.Series(HARD_SCORE, split_scores['hard']),
            )
            measured_metrics, _ = score_metrics(valid, {
                SCORE_A: score34,
                ARCHIVE_VARIANT: archived37,
                UNIFORM_SCORE: split_scores['uniform'],
                HARD_SCORE: split_scores['hard'],
            }, {}, reference=SCORE_A)
            metrics = {
                'archived_37': measured_metrics[ARCHIVE_VARIANT],
                'uniform': measured_metrics[UNIFORM_SCORE],
                'hard': measured_metrics[HARD_SCORE],
            }

            paired[day, gap] = {
                'uniform_vs_archived': paired_delta(valid, split_scores['uniform'], archived37),
                'hard_vs_archived': paired_delta(valid, split_scores['hard'], archived37),
                'hard_vs_uniform': paired_delta(valid, split_scores['hard'], split_scores['uniform']),
                'contact_hard_vs_uniform': paired_delta(
                    valid, split_scores['hard'], split_scores['uniform'], contacts=True,
                ),
            }
            record = {
                'day': day, 'gap': gap, 'cutoff_day': day - gap,
                'metrics': metrics,
                'pair_audits': {name: preflight[day, gap, name] for name in ('uniform', 'hard')},
                'margin_coverage': {
                    name: margin_coverage(valid, split_margins[name])
                    for name in ('uniform', 'hard')
                },
                'paired_delta': {
                    name: {'mean': float(delta.mean()), 'ci95': paired_ci(delta)}
                    for name, delta in paired[day, gap].items()
                },
                'top10_turnover': {
                    'uniform_vs_archived': top10_turnover(
                        valid, archived37, split_scores['uniform'],
                    ),
                    'hard_vs_uniform': top10_turnover(
                        valid, split_scores['uniform'], split_scores['hard'],
                    ),
                },
            }
            records.append(record)
            prediction.write_parquet(args.output / f'validation-day-{day}-gap-{gap}.parquet')
            metrics_log.write(json.dumps(record) + '\n')
            metrics_log.flush()
            print(json.dumps(record), flush=True)
            del train

    regular = [record for record in records if record['gap'] == 0]
    gap3 = next(record for record in records if record['gap'] == 3)
    means = {
        branch: {
            metric: float(np.mean([row['metrics'][branch][metric] for row in regular]))
            for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')
        }
        for branch in ('archived_37', 'uniform', 'hard')
    }
    gates = {
        'mean_ndcg_above_archived_37': means['hard']['ndcg'] > ARCHIVE_GATES['mean_ndcg'],
        'mean_contact_ndcg_at_least_archived_37': (
            means['hard']['contact_ndcg'] >= ARCHIVE_GATES['mean_contact_ndcg']
        ),
        'gap3_ndcg_at_least_archived_37': (
            gap3['metrics']['hard']['ndcg'] >= ARCHIVE_GATES['gap3_ndcg']
        ),
    }
    diagnostics.update({
        'mean_days_2_4': means,
        'gap_day_4': gap3['metrics'],
        'gates_vs_archived_37': gates,
        'accepted_vs_archived_37': all(gates.values()),
    })
    pooled_ndcg = np.zeros(1000, dtype=np.float64)
    pooled_contact = np.zeros(1000, dtype=np.float64)
    regular_splits = [(day, gap) for day, gap in SPLITS if gap == 0]
    for day, gap in regular_splits:
        for pooled, name in ((pooled_ndcg, 'hard_vs_uniform'),
                             (pooled_contact, 'contact_hard_vs_uniform')):
            rng = np.random.default_rng(42 + day)
            delta = paired[day, gap][name]
            draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
            pooled += delta[draws].mean(axis=1) / len(regular_splits)
    summary = {
        'mean_days_2_4': means,
        'gap_day_4': gap3['metrics'],
        'gates_vs_archived_37': gates,
        'accepted_vs_archived_37': all(gates.values()),
        'paired_ci95_hard_vs_uniform_regular': np.quantile(pooled_ndcg, [.025, .975]).tolist(),
        'paired_ci95_contact_hard_vs_uniform_regular': np.quantile(
            pooled_contact, [.025, .975],
        ).tolist(),
    }
    (args.output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n',
                                                  encoding='utf-8')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n',
                                               encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
