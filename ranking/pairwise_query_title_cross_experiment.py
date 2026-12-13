"""Matched query/title cross-token feature test for experiment 40."""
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
    predict_standardized, preference_pairs,
)
from ranking.pairwise_query_title_cross import (
    CROSS_FEATURES, augment_pairwise_matrix, canonical_csr_sha256,
    cross_pairwise_matrix, make_cross_hasher, predict_cross_standardized,
)
from ranking.pairwise_query_title_experiment import (
    BASELINE_DIR, MARGIN as ARCHIVE_MARGIN, MIX_WEIGHT,
    RUN_DIR as ARCHIVE_DIR, SCORE_A, VARIANT as ARCHIVE_SCORE,
    margin_coverage, paired_ci, paired_delta, read_controls, top10_turnover,
)
from ranking.pairwise_query_title_experiment import pair_fingerprint
from ranking.ranking_followups import score_metrics

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'
RUN_DIR = EXPERIMENTS / '40-query-title-cross-interactions'
PREVIOUS = ARCHIVE_DIR
ORACLE_PATH = Path(__file__).with_name('fixtures') / 'pairwise_query_title_cross_experiment.json'
UNIFORM_SCORE = '40_uniform_replay_score'
CROSS_SCORE = '40_query_title_cross_score'
UNIFORM_MARGIN = '40_uniform_replay_margin'
CROSS_MARGIN = '40_query_title_cross_margin'
ARCHIVE_GATES = {
    'mean_ndcg': 0.3021523853641255,
    'mean_contact_ndcg': 0.3750023526811967,
    'gap3_ndcg': 0.29708671145690374,
}
ORACLE = {(row['day'], row['gap']): row
          for row in json.loads(ORACLE_PATH.read_text(encoding='utf-8'))}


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


def sha256_bytes(value):
    return sha256(value).hexdigest()


def target_pair_fingerprint(train, winners, losers):
    target = train['target'].to_numpy()
    pairs = np.column_stack((target[winners], target[losers])).astype('i1', copy=False)
    return sha256_bytes(pairs.tobytes(order='C'))


def symmetric_label_fingerprint(n_pairs):
    labels = np.repeat(np.asarray([1, 0], dtype='i1'), n_pairs)
    return sha256_bytes(labels.tobytes(order='C'))


def preflight_split(train, day, gap):
    winners, losers, sampled = preference_pairs(train, seed=SEED)
    base, base_zero, keep = pairwise_matrix(train, winners, losers)
    kept_winners, kept_losers = winners[keep], losers[keep]
    if base_zero != len(winners) - len(kept_winners):
        raise ValueError(f'Base zero mask length mismatch day={day} gap={gap}')
    cross, cross_info = cross_pairwise_matrix(train, kept_winners, kept_losers)
    augmented = augment_pairwise_matrix(base, cross)
    audit = {
        'day': int(day), 'gap': int(gap), 'cutoff': int(day - gap),
        'train_rows': int(train.height),
        'sampled': int(len(winners)), 'kept': int(len(kept_winners)),
        'base_zero': int(base_zero),
        'kept_pairs_with_nonzero_cross': cross_info['pairs_with_nonzero_cross'],
        'raw_cross_incidence_kept_unique_rows': cross_info['raw_cross_incidence_unique_rows'],
        'sha256_sampled_indices': pair_fingerprint(winners, losers),
        'sha256_kept_indices': pair_fingerprint(kept_winners, kept_losers),
        'sha256_kept_target_pairs': target_pair_fingerprint(train, kept_winners, kept_losers),
        'sha256_symmetric_label_vector': symmetric_label_fingerprint(len(kept_winners)),
        'symmetric_training_rows': int(base.shape[0]),
        'base_nnz': int(base.nnz), 'cross_nnz': int(cross.nnz),
        'augmented_nnz': int(augmented.nnz),
        'base_csr_sha256': canonical_csr_sha256(base),
        'cross_csr_sha256': canonical_csr_sha256(cross),
        'augmented_csr_sha256': canonical_csr_sha256(augmented),
        'sampling': sampled,
    }
    return kept_winners, kept_losers, audit


def verify_oracle(audit):
    expected = ORACLE[audit['day'], audit['gap']]
    checked = (
        'cutoff', 'train_rows', 'sampled', 'kept', 'base_zero',
        'kept_pairs_with_nonzero_cross', 'raw_cross_incidence_kept_unique_rows',
        'sha256_sampled_indices', 'sha256_kept_indices', 'sha256_kept_target_pairs',
        'sha256_symmetric_label_vector', 'symmetric_training_rows', 'base_nnz',
        'cross_nnz', 'augmented_nnz', 'base_csr_sha256', 'cross_csr_sha256',
        'augmented_csr_sha256',
    )
    for key in checked:
        if audit[key] != expected[key]:
            raise ValueError(
                f'Independent #40 oracle mismatch day={audit["day"]} gap={audit["gap"]}: '
                f'{key}={audit[key]!r}, expected={expected[key]!r}'
            )
    if expected['revivable_pairs_excluded'] != 0:
        raise ValueError('Oracle unexpectedly contains base-zero pairs revived by cross features')


def bitwise_equal(left, right, label):
    left = np.asarray(left)
    right = np.asarray(right)
    if left.dtype != right.dtype or left.shape != right.shape or left.tobytes() != right.tobytes():
        raise ValueError(f'Bitwise #37 replay mismatch: {label}')


def require_alignment(valid, controls, previous, day, gap):
    for first, second, what in (
        (valid, controls, 'raw/control'),
        (valid, previous, 'raw/archive37'),
    ):
        if not first.select(KEYS + ['target']).equals(second.select(KEYS + ['target'])):
            raise ValueError(f'{what} key/target alignment mismatch day={day} gap={gap}')


def require_rebuilt_base(train, winners, losers, expected):
    base, skipped, keep = pairwise_matrix(train, winners, losers)
    if skipped or not keep.all():
        raise ValueError('Frozen #37 kept pairs changed during matrix rebuild')
    if (base.shape[0] != expected['symmetric_training_rows']
            or base.nnz != expected['base_nnz']
            or canonical_csr_sha256(base) != expected['base_csr_sha256']):
        raise ValueError('Rebuilt frozen #37 base CSR differs from preflight/oracle')
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('DS Bootcamp Classic ML + LLM 27w1'))
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--controls', type=Path, default=BASELINE_DIR)
    parser.add_argument('--output', type=Path, default=RUN_DIR)
    parser.add_argument('--fit', action='store_true',
                        help='Fit four bitwise #37 controls, then four cross-feature candidates')
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve(), ARCHIVE_DIR.resolve()):
        parser.error('Output directory must differ from archive #37 and #34 controls')
    args.output.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    log = (args.output / 'train.log').open('w', encoding='utf-8')
    sys.stdout = Tee(sys.__stdout__, log)
    print(f'Experiment #40: data={args.data}, output={args.output}, fit={args.fit}', flush=True)
    if not args.fit:
        print('Preflight only; pass --fit to run eight registered SGD fits.', flush=True)

    raw = load(args.data / 'train.csv.gz')
    expected_34 = read_controls({'34-peer-title-similarity': (SCORE_A,)})
    archive_metrics = {}
    with (args.previous / 'metrics.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            archive_metrics[row['day'], row['gap']] = row['metrics'][ARCHIVE_SCORE]

    # Validate all archived folds and metric records before generating any features.
    split_inputs = {}
    for day, gap in SPLITS:
        previous = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
        controls = pl.read_parquet(args.controls / f'validation-day-{day}-gap-{gap}.parquet')
        valid = raw.filter(pl.col('day') == day).sort(KEYS)
        require_alignment(valid, controls, previous, day, gap)
        score34 = controls[SCORE_A].to_numpy()
        archived_score = previous[ARCHIVE_SCORE].to_numpy()
        archived_margin = previous[ARCHIVE_MARGIN].to_numpy()
        bitwise_equal(archived_score, score34 + MIX_WEIGHT * archived_margin,
                      f'archive score formula day={day} gap={gap}')
        metric_scores, _ = score_metrics(
            previous, {SCORE_A: score34, ARCHIVE_SCORE: archived_score}, {}, reference=SCORE_A,
        )
        for version in (SCORE_A, ARCHIVE_SCORE):
            expected_ndcg = expected_34[day, gap][SCORE_A] if version == SCORE_A else \
                archive_metrics[day, gap]['ndcg']
            if not np.isclose(metric_scores[version]['ndcg'], expected_ndcg, atol=1e-8, rtol=0):
                raise ValueError(f'Archive metric mismatch {version} day={day} gap={gap}')
        split_inputs[day, gap] = (
            previous, controls, valid, score34, archived_score, archived_margin,
        )

    plans, preflight = {}, {}
    for day, gap in SPLITS:
        train = raw.filter(pl.col('day') < day - gap).sort(KEYS)
        print(f'Preflight frozen #37 pairs and cross CSR day={day} gap={gap}', flush=True)
        winners, losers, audit = preflight_split(train, day, gap)
        verify_oracle(audit)
        plans[day, gap] = winners, losers
        preflight[day, gap] = audit
        print(json.dumps(audit, sort_keys=True), flush=True)
        del train

    (args.output / 'preflight.json').write_text(
        json.dumps([preflight[key] for key in SPLITS], indent=2) + '\n', encoding='utf-8',
    )
    print('All four #40 raw CSR plans matched the independent oracle.', flush=True)
    if not args.fit:
        sys.stdout = original_stdout
        log.close()
        return

    # Fit the unchanged #37 base model on the exact frozen pair order first.
    uniform, uniform_margins = {}, {}
    for day, gap in SPLITS:
        previous, controls, valid, score34, archived_score, archived_margin = split_inputs[day, gap]
        train = raw.filter(pl.col('day') < day - gap).sort(KEYS)
        winners, losers = plans[day, gap]
        base = require_rebuilt_base(train, winners, losers, preflight[day, gap])
        print(f'Fit U replay day={day} gap={gap} pairs={len(winners):,}', flush=True)
        model, _ = fit_prepared_pairwise_ranker(base)
        z_uniform = predict_standardized((make_hasher(), model), valid)
        score_uniform = score34 + MIX_WEIGHT * z_uniform
        bitwise_equal(z_uniform, archived_margin, f'z_U day={day} gap={gap}')
        bitwise_equal(score_uniform, archived_score, f'score_U day={day} gap={gap}')
        uniform[day, gap] = score_uniform
        uniform_margins[day, gap] = z_uniform
        print(f'U replay bitwise PASS day={day} gap={gap}', flush=True)
        del base, model, train

    print('All four U replay checks passed bitwise; starting cross-feature fits.', flush=True)
    hard_scores, hard_margins, model_info = {}, {}, {}
    for day, gap in SPLITS:
        previous, controls, valid, score34, archived_score, archived_margin = split_inputs[day, gap]
        train = raw.filter(pl.col('day') < day - gap).sort(KEYS)
        winners, losers = plans[day, gap]
        audit = preflight[day, gap]
        base = require_rebuilt_base(train, winners, losers, audit)
        cross, cross_info = cross_pairwise_matrix(train, winners, losers)
        if (cross.nnz != audit['cross_nnz']
                or canonical_csr_sha256(cross) != audit['cross_csr_sha256']):
            raise ValueError(f'Rebuilt cross CSR differs from preflight day={day} gap={gap}')
        augmented = augment_pairwise_matrix(base, cross)
        if (augmented.nnz != audit['augmented_nnz']
                or canonical_csr_sha256(augmented) != audit['augmented_csr_sha256']):
            raise ValueError(f'Rebuilt augmented CSR differs from preflight day={day} gap={gap}')
        print(
            f'Fit H cross candidate day={day} gap={gap} pairs={len(winners):,} '
            f'rows={augmented.shape[0]:,} nnz={augmented.nnz:,}', flush=True,
        )
        model, info = fit_prepared_pairwise_ranker(augmented)
        model_state = (make_hasher(), make_cross_hasher(), model)
        z_hard = predict_cross_standardized(model_state, valid)
        score_hard = score34 + MIX_WEIGHT * z_hard
        if not np.isfinite(score_hard).all():
            raise ValueError(f'Non-finite H score day={day} gap={gap}')
        hard_scores[day, gap] = score_hard
        hard_margins[day, gap] = z_hard
        model_info[f'day{day}_gap{gap}'] = info
        del base, cross, augmented, model, model_state, train

    records, paired = [], {}
    metrics_path = args.output / 'metrics.jsonl'
    metrics_path.write_text('', encoding='utf-8')
    for day, gap in SPLITS:
        previous, controls, valid, score34, archived_score, archived_margin = split_inputs[day, gap]
        z_uniform, z_hard = uniform_margins[day, gap], hard_margins[day, gap]
        score_uniform, score_hard = uniform[day, gap], hard_scores[day, gap]
        metrics, _ = score_metrics(valid, {
            SCORE_A: score34,
            'archive37': archived_score,
            'U': score_uniform,
            'H': score_hard,
        }, {}, reference=SCORE_A)
        # Check the literal U replay is retained through the metric/serialization path.
        bitwise_equal(metrics['U']['ndcg'], metrics['archive37']['ndcg'],
                      f'U metric day={day} gap={gap}')
        paired[day, gap] = {
            'H-U': paired_delta(valid, score_hard, score_uniform),
            'H-archive37': paired_delta(valid, score_hard, archived_score),
            'U-archive37': paired_delta(valid, score_uniform, archived_score),
            'contact_H-U': paired_delta(valid, score_hard, score_uniform, contacts=True),
        }
        prediction = controls.with_columns(
            pl.Series(ARCHIVE_MARGIN, archived_margin),
            pl.Series(ARCHIVE_SCORE, archived_score),
            pl.Series(UNIFORM_MARGIN, z_uniform),
            pl.Series(CROSS_MARGIN, z_hard),
            pl.Series(UNIFORM_SCORE, score_uniform),
            pl.Series(CROSS_SCORE, score_hard),
        )
        record = {
            'day': day, 'gap': gap, 'cutoff_day': day - gap,
            'metrics': metrics,
            'pair_preflight': preflight[day, gap],
            'margin_coverage': {
                'uniform': margin_coverage(valid, z_uniform),
                'cross': margin_coverage(valid, z_hard),
            },
            'paired_delta': {
                name: {'mean': float(delta.mean()), 'ci95': paired_ci(delta)}
                for name, delta in paired[day, gap].items()
            },
            'top10_turnover': {
                'H_vs_U': top10_turnover(valid, score_uniform, score_hard),
                'U_vs_archive37': top10_turnover(valid, archived_score, score_uniform),
            },
        }
        records.append(record)
        prediction.write_parquet(args.output / f'validation-day-{day}-gap-{gap}.parquet')
        with metrics_path.open('a', encoding='utf-8') as metrics_log:
            metrics_log.write(json.dumps(record) + '\n')
            metrics_log.flush()
        print(json.dumps(record), flush=True)

    regular = [record for record in records if record['gap'] == 0]
    gap3 = next(record for record in records if record['gap'] == 3)
    means = {
        version: {
            metric: float(np.mean([row['metrics'][version][metric] for row in regular]))
            for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')
        }
        for version in ('archive37', 'U', 'H')
    }
    gates = {
        'mean_ndcg_above_archive37': means['H']['ndcg'] > ARCHIVE_GATES['mean_ndcg'],
        'mean_contact_ndcg_at_least_archive37': (
            means['H']['contact_ndcg'] >= ARCHIVE_GATES['mean_contact_ndcg']
        ),
        'gap3_ndcg_at_least_archive37': (
            gap3['metrics']['H']['ndcg'] >= ARCHIVE_GATES['gap3_ndcg']
        ),
    }
    pooled = {name: np.zeros(1000, dtype=np.float64)
              for name in ('H-U-ndcg', 'H-U-contact', 'H-archive37-ndcg',
                           'H-archive37-contact', 'U-archive37-ndcg')}
    regular_splits = [(day, gap) for day, gap in SPLITS if gap == 0]
    for day, gap in regular_splits:
        for name, pooled_values in pooled.items():
            rng = np.random.default_rng(42 + day)
            if name == 'H-U-ndcg':
                delta = paired[day, gap]['H-U']
            elif name == 'H-U-contact':
                delta = paired[day, gap]['contact_H-U']
            elif name == 'H-archive37-ndcg':
                delta = paired[day, gap]['H-archive37']
            elif name == 'U-archive37-ndcg':
                delta = paired[day, gap]['U-archive37']
            else:
                delta = paired_delta(
                    split_inputs[day, gap][2], hard_scores[day, gap],
                    split_inputs[day, gap][4], contacts=True,
                )
            draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
            pooled_values += delta[draws].mean(axis=1) / len(regular_splits)
    summary = {
        'mean_days_2_4': means,
        'gap_day_4': {name: gap3['metrics'][name] for name in ('archive37', 'U', 'H')},
        'gates_vs_archive37': gates,
        'accepted_vs_archive37': all(gates.values()),
        'pooled_ci95_regular': {
            name: np.quantile(values, [.025, .975]).tolist()
            for name, values in pooled.items()
        },
    }
    diagnostics = {
        'sklearn_version': sklearn.__version__,
        'base_features': {
            'n_features': FEATURES, 'definition': 'unchanged experiment 37 q_in_t/q_only/t_only',
        },
        'cross_features': {
            'n_features': CROSS_FEATURES, 'input_type': 'dict', 'alternate_sign': False,
            'dtype': 'float32', 'key': 'qx_t:{query_token}|{title_token}',
            'all_q_ne_t_pairs': True, 'cap': None,
            'batch_size': 10_000,
        },
        'mix_weight': MIX_WEIGHT,
        'u_replay_bitwise_passed_all_splits': True,
        'preflight_by_split': {
            f'day{day}_gap{gap}': preflight[day, gap] for day, gap in SPLITS
        },
        'model_by_split': model_info,
        'mean_days_2_4': means,
        'gap_day_4': summary['gap_day_4'],
        'gates_vs_archive37': gates,
        'accepted_vs_archive37': all(gates.values()),
    }
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n',
                                               encoding='utf-8')
    (args.output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n',
                                                  encoding='utf-8')
    print(json.dumps(summary), flush=True)
    sys.stdout = original_stdout
    log.close()


if __name__ == '__main__':
    main()
