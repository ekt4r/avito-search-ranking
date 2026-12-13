"""Train the joint #41 ranker with #38/#40 item blocks and #39 hard pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ranking.improvements import load
from ranking.pctr_blend import KEYS, SPLITS
from ranking.peer_title_similarity import day0_idf_corpus
from ranking.pairwise_query_title import (
    EPSILON, FEATURES, fit_prepared_pairwise_ranker, make_hasher, pairwise_matrix,
    query_standardize,
)
from ranking.pairwise_query_title_joint import (
    JOINT_FEATURES, joint_item_matrix, joint_pairwise_matrix,
    last_viewed_features_chunked, predict_joint_standardized,
)
from ranking.pairwise_query_title_sampling import sample_hard_pairs, pair_fingerprint
from ranking.pairwise_query_title_hard_negative_experiment import (
    BASELINE_DIR, ARCHIVE_DIR, ARCHIVE_GATES, HARD_SCORE, SCORE_A,
    preflight_one, verify_oracle, verify_seed43,
)
from ranking.pairwise_query_title_cross import make_cross_hasher
from ranking.pairwise_query_title_cross import canonical_csr_sha256
from ranking.pairwise_query_title_experiment import (
    MIX_WEIGHT, MARGIN as ARCHIVE_MARGIN, VARIANT as ARCHIVE_VARIANT,
    paired_delta, paired_ci, top10_turnover,
)
from ranking.ranking_followups import score_metrics

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'
RUN_DIR = EXPERIMENTS / '41-pairwise-joint'
SCORE = '41_joint_hard_pairwise'
MARGIN = '41_joint_z_margin'


def feature_frame(rows, corpus):
    values, eligible = last_viewed_features_chunked(rows, corpus)
    return rows.with_columns(
        pl.Series('last_viewed_item_similarity', values, dtype=pl.Float32),
        pl.Series('last_viewed_item_similarity_eligible', eligible, dtype=pl.Boolean),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('DS Bootcamp Classic ML + LLM 27w1'))
    parser.add_argument('--output', type=Path, default=RUN_DIR)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    if args.output.resolve() in (ARCHIVE_DIR.resolve(), BASELINE_DIR.resolve()):
        parser.error('Output must differ from archived controls')
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'#41 preflight/fit={args.fit} output={args.output}', flush=True)
    raw = load(args.data / 'train.csv.gz')
    corpus = day0_idf_corpus(raw.filter(pl.col('day') == 0))
    if (corpus['n'], len(corpus['df'])) != (63305, 40825):
        raise ValueError('Frozen day-0 IDF corpus differs from #38 oracle')
    plans, validation, validation_features, matrix_audits = {}, {}, {}, {}
    for day, gap in SPLITS:
        train = raw.filter(pl.col('day') < day-gap).sort(KEYS)
        valid = raw.filter(pl.col('day') == day).sort(KEYS)
        archive = pl.read_parquet(ARCHIVE_DIR / f'validation-day-{day}-gap-{gap}.parquet')
        controls = pl.read_parquet(BASELINE_DIR / f'validation-day-{day}-gap-{gap}.parquet')
        for frame, name in ((valid, 'raw'), (controls, '#34'), (archive, '#37')):
            if not frame.select(KEYS + ['target']).equals(valid.select(KEYS + ['target'])):
                raise ValueError(f'{name} validation key/target mismatch day={day} gap={gap}')
        score34 = controls[SCORE_A].to_numpy().astype(np.float64, copy=False)
        archived_score = archive[ARCHIVE_VARIANT].to_numpy().astype(np.float64, copy=False)
        archived_margin = archive[ARCHIVE_MARGIN].to_numpy().astype(np.float64, copy=False)
        if not np.array_equal(archived_score, score34 + MIX_WEIGHT * archived_margin):
            raise ValueError(f'Archived #37 score replay mismatch day={day} gap={gap}')
        # #39 exact hard-pair oracle and seed-43 stability audit; retain only the
        # base-#37 nonzero mask, as in #39, before adding new feature blocks.
        prepared = preflight_one(train, day, gap, 'hard')
        winners, losers, _, keep, base_matrix, audit = prepared
        verify_oracle(audit)
        verify_seed43(train, day, gap, 'hard')
        plans[day, gap] = winners[keep], losers[keep]
        print(json.dumps({'day': day, 'gap': gap, 'pairs': len(winners[keep]),
                          'base_nnz': int(base_matrix.nnz),
                          'pair_sha256': pair_fingerprint(winners[keep], losers[keep])}), flush=True)
        del base_matrix, train
        # Build every full #41 training matrix before any model fit. This checks
        # that new blocks preserve the frozen #39 pair mask and pair order.
        train = feature_frame(raw.filter(pl.col('day') < day-gap).sort(KEYS), corpus)
        winners, losers = plans[day, gap]
        used = np.unique(np.r_[winners, losers])
        item_matrix, block_info = joint_item_matrix(train, used)
        joint, retained = joint_pairwise_matrix(train, winners, losers, item_matrix, used)
        if retained != len(winners) or joint.shape != (2*len(winners), JOINT_FEATURES):
            raise ValueError(f'Joint matrix/pair mask mismatch day={day} gap={gap}')
        if not np.isfinite(joint.data).all():
            raise ValueError(f'Non-finite joint matrix day={day} gap={gap}')
        half = joint.shape[0] // 2
        reverse_error = joint[:half] + joint[half:]
        reverse_error.eliminate_zeros()
        if reverse_error.nnz:
            raise ValueError(f'Pair direction symmetry mismatch day={day} gap={gap}')
        matrix_audits[day, gap] = {
            'shape': list(joint.shape), 'nnz': int(joint.nnz),
            'sha256': canonical_csr_sha256(joint), 'blocks': block_info,
            'pairs': int(len(winners)),
        }
        print(json.dumps({'day': day, 'gap': gap, **matrix_audits[day, gap]}, sort_keys=True), flush=True)
        del train, item_matrix, joint, reverse_error
        if day not in validation_features:
            validation_features[day] = feature_frame(valid, corpus)
        elif not validation_features[day].select(KEYS + ['target']).equals(
            valid.select(KEYS + ['target']),
        ):
            raise ValueError('Validation feature cache key/target alignment differs')
        validation[day, gap] = (validation_features[day], archive, controls)
    if not args.fit:
        (args.output / 'preflight.json').write_text(json.dumps({
            'splits': [{'day': d, 'gap': g, 'pairs': int(len(plans[d, g][0]))}
                       for d, g in SPLITS],
            'day0_idf_documents': corpus['n'], 'day0_idf_vocab': len(corpus['df']),
            'joint_matrices': {f'day{d}_gap{g}': matrix_audits[d, g] for d, g in SPLITS},
        }, indent=2) + '\n', encoding='utf-8')
        print('Preflight passed; no model fit run. Add --fit to train.', flush=True)
        return

    records, paired = [], {}
    with (args.output / 'metrics.jsonl').open('w', encoding='utf-8') as log:
        for day, gap in SPLITS:
            train = feature_frame(raw.filter(pl.col('day') < day-gap).sort(KEYS), corpus)
            valid, archive, controls = validation[day, gap]
            winners, losers = plans[day, gap]
            used = np.unique(np.r_[winners, losers])
            items, block_info = joint_item_matrix(train, used)
            matrix, retained = joint_pairwise_matrix(train, winners, losers, items, used)
            if retained != len(winners):
                raise ValueError('Joint pair matrix unexpectedly changed the frozen hard pair mask')
            expected_matrix = matrix_audits[day, gap]
            if (list(matrix.shape) != expected_matrix['shape']
                    or matrix.nnz != expected_matrix['nnz']
                    or canonical_csr_sha256(matrix) != expected_matrix['sha256']):
                raise ValueError(f'Joint matrix changed after preflight day={day} gap={gap}')
            print(f'FIT #41 day={day} gap={gap} pairs={len(winners):,} '
                  f'rows={matrix.shape[0]:,} nnz={matrix.nnz:,} blocks={block_info}', flush=True)
            model, model_info = fit_prepared_pairwise_ranker(matrix)
            z = predict_joint_standardized(
                (make_hasher(), make_cross_hasher(), model), valid,
            )
            hard_archive = pl.read_parquet(
                EXPERIMENTS / '39-pairwise-hard-negative' / f'validation-day-{day}-gap-{gap}.parquet',
            )
            if not hard_archive.select(KEYS + ['target']).equals(valid.select(KEYS + ['target'])):
                raise ValueError(f'#39 hard score alignment mismatch day={day} gap={gap}')
            score34 = controls[SCORE_A].to_numpy().astype(np.float64, copy=False)
            score = score34 + MIX_WEIGHT*z
            if not np.isfinite(score).all():
                raise ValueError('Non-finite #41 scores')
            candidate = valid.with_columns(pl.Series(SCORE, score), pl.Series(MARGIN, z))
            hard_score = hard_archive[HARD_SCORE].to_numpy().astype(np.float64, copy=False)
            scores = {SCORE: score, 'archived_37': archive[ARCHIVE_VARIANT].to_numpy(),
                      'archived_39_hard': hard_score}
            metrics, _ = score_metrics(candidate, scores, {}, reference='archived_37')
            baseline = archive['37_pairwise_query_title_blend'].to_numpy().astype(np.float64, copy=False)
            delta = paired_delta(valid, score, baseline)
            cdelta = paired_delta(valid, score, baseline, contacts=True)
            hard_delta = paired_delta(valid, score, hard_score)
            rec = {
                'day': day, 'gap': gap, 'metrics': metrics,
                'paired_ndcg_vs_37': {'mean_delta': float(delta.mean()), 'ci95': paired_ci(delta)},
                'paired_contact_ndcg_vs_37': {'mean_delta': float(cdelta.mean()), 'ci95': paired_ci(cdelta)},
                'paired_ndcg_vs_39_hard': {'mean_delta': float(hard_delta.mean()), 'ci95': paired_ci(hard_delta)},
                'top10_turnover_vs_37': top10_turnover(valid, score, baseline),
                'pairs': int(len(winners)), 'feature_blocks': block_info,
                'model': model_info,
            }
            candidate.write_parquet(args.output / f'validation-day-{day}-gap-{gap}.parquet')
            log.write(json.dumps(rec) + '\n'); log.flush()
            print(json.dumps(rec), flush=True)
            records.append(rec); paired[day, gap] = (delta, cdelta)
            del matrix, items, train, model
    regular = [r for r in records if r['gap'] == 0]
    gap3 = next(r for r in records if r['gap'] == 3)
    means = {k: float(np.mean([r['metrics'][SCORE][k] for r in regular]))
             for k in ('ndcg', 'contact_ndcg', 'contact_hit10')}
    pooled = {'ndcg': np.zeros(1000), 'contact': np.zeros(1000)}
    for rec in regular:
        delta, contact_delta = paired[rec['day'], rec['gap']]
        for name, values in (('ndcg', delta), ('contact', contact_delta)):
            rng = np.random.default_rng(42 + rec['day'])
            indices = rng.integers(len(values), size=(1000, len(values)), dtype=np.int32)
            pooled[name] += values[indices].mean(axis=1) / len(regular)
    gates = {
        'mean_ndcg': means['ndcg'] > ARCHIVE_GATES['mean_ndcg'],
        'contact_ndcg': means['contact_ndcg'] >= ARCHIVE_GATES['mean_contact_ndcg'],
        'gap3_ndcg': gap3['metrics'][SCORE]['ndcg'] >= ARCHIVE_GATES['gap3_ndcg'],
    }
    summary = {'mean_days_2_4': means, 'gap3': gap3['metrics'][SCORE],
               'gates_vs_37': gates, 'accepted_vs_37': all(gates.values()),
               'mean_ndcg_delta_vs_37': means['ndcg'] - float(np.mean([
                   r['metrics']['archived_37']['ndcg'] for r in regular
               ])),
               'mean_contact_ndcg_delta_vs_37': means['contact_ndcg'] - float(np.mean([
                   r['metrics']['archived_37']['contact_ndcg'] for r in regular
               ])),
               'mean_ndcg_delta_vs_39_hard': float(np.mean([
                   r['paired_ndcg_vs_39_hard']['mean_delta'] for r in regular
               ])),
               'paired_ci_regular_by_day': {str(r['day']): r['paired_ndcg_vs_37']['ci95'] for r in regular},
               'pooled_paired_ci95_vs_37_regular': {
                   name: np.quantile(values, [.025, .975]).tolist()
                   for name, values in pooled.items()
               }}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
