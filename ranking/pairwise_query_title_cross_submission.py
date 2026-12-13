"""Fit experiment 40 on all train rows and package its test ranking scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ranking.improvements import load
from ranking.pctr_blend import KEYS
from ranking.pairwise_query_title import (
    fit_prepared_pairwise_ranker, make_hasher, prepare_pairwise_training,
)
from ranking.pairwise_query_title_cross import (
    augment_pairwise_matrix, cross_pairwise_matrix, make_cross_hasher,
    predict_cross_standardized,
)
from ranking.pairwise_query_title_submission import require_same_keys, top10_turnover

DEFAULT_DATA = Path('DS Bootcamp Classic ML + LLM 27w1')
DEFAULT_BASELINE34 = Path('experiments/34-peer-title-similarity/submission-34.csv')
DEFAULT_BASELINE37 = Path('experiments/37-pairwise-query-title/full-test/submission-37.csv')
DEFAULT_OUTPUT = Path('experiments/40-query-title-cross-interactions/full-test')
MIX_WEIGHT = 0.10


def read_scores(path: Path, label: str) -> pl.DataFrame:
    scores = pl.read_csv(path, schema_overrides={
        'search_id': pl.String, 'item_id': pl.String, 'score': pl.Float64,
    }).sort(KEYS)
    if not np.isfinite(scores['score'].to_numpy()).all():
        raise ValueError(f'{label} contains non-finite scores')
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--baseline34', type=Path, default=DEFAULT_BASELINE34)
    parser.add_argument('--baseline37', type=Path, default=DEFAULT_BASELINE37)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = load(args.data / 'train.csv.gz').sort(KEYS)
    test = load(args.data / 'test.csv.gz').sort(KEYS)
    baseline34 = read_scores(args.baseline34, '#34 baseline')
    baseline37 = read_scores(args.baseline37, '#37 baseline')
    sample = pl.read_csv(args.data / 'sample_submission.csv', schema_overrides={
        'search_id': pl.String, 'item_id': pl.String,
    }).sort(KEYS)
    require_same_keys(test, baseline34, sample)
    require_same_keys(test, baseline37, sample)

    print(f'Preparing full-train #40 pairs: {train.height:,} rows', flush=True)
    base, winners, losers, audit = prepare_pairwise_training(train)
    if not len(winners):
        raise ValueError('No non-zero pairwise preferences in full train')

    # Guard the unchanged #37 base/sample contract against its full-test record.
    reference_path = Path('experiments/37-pairwise-query-title/full-test/diagnostics.json')
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    reference_pairs = reference['pair_sampling']
    for key in ('sampled_preference_pairs', 'zero_difference_pairs_skipped',
                'effective_preference_pairs', 'symmetric_training_rows', 'training_nnz'):
        if audit[key] != reference_pairs[key]:
            raise ValueError(f'#37 full-train replay mismatch for {key}: '
                             f'{audit[key]} != {reference_pairs[key]}')

    cross, cross_info = cross_pairwise_matrix(train, winners, losers)
    matrix = augment_pairwise_matrix(base, cross)
    if matrix.shape[0] != 2 * len(winners) or not np.isfinite(matrix.data).all():
        raise ValueError('Invalid #40 full-train augmented matrix')
    print(json.dumps({
        'sampled_pairs': audit['sampled_preference_pairs'],
        'zero_base_pairs_skipped': audit['zero_difference_pairs_skipped'],
        'effective_pairs': len(winners),
        'base_nnz': int(base.nnz), 'cross_nnz': int(cross.nnz),
        'joint_nnz': int(matrix.nnz), **cross_info,
    }, sort_keys=True), flush=True)

    print('Fitting full-train #40 SGD ranker', flush=True)
    model, model_info = fit_prepared_pairwise_ranker(matrix)
    if model is None:
        raise ValueError('#40 pairwise model was not fit')
    print(f'Predicting #40 scores for {test.height:,} test rows', flush=True)
    margin = predict_cross_standardized((make_hasher(), make_cross_hasher(), model), test)
    score34 = baseline34['score'].to_numpy().astype(np.float64, copy=False)
    score37 = baseline37['score'].to_numpy().astype(np.float64, copy=False)
    score40 = score34 + MIX_WEIGHT * margin
    if not np.isfinite(margin).all() or not np.isfinite(score40).all():
        raise ValueError('Candidate #40 scores contain non-finite values')

    submission = test.select(KEYS).with_columns(pl.Series('score', score40))
    output_csv = args.output_dir / 'submission-40.csv'
    submission.write_csv(output_csv)
    search_ids = test['search_id'].to_numpy()
    starts = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1]
    stops = np.r_[starts[1:], len(test)]
    diagnostics = {
        'experiment': 40,
        'rows_train': train.height,
        'rows_test': test.height,
        'pair_sampling': audit,
        'cross_pairwise': cross_info,
        'matrix': {
            'shape': list(matrix.shape), 'base_nnz': int(base.nnz),
            'cross_nnz': int(cross.nnz), 'joint_nnz': int(matrix.nnz),
        },
        'model': model_info,
        'mix_weight': MIX_WEIGHT,
        'score_formula': 'score34 + 0.10 * within-search z_margin40',
        'finite_scores': True,
        'test_searches': int(len(starts)),
        'test_searches_with_varying_margin': int(sum(
            np.unique(margin[start:stop]).size > 1 for start, stop in zip(starts, stops)
        )),
        'test_rows_with_nonzero_margin': int(np.count_nonzero(margin)),
        'test_top10_turnover_vs_34_all_searches': top10_turnover(test, score34, score40),
        'test_top10_turnover_vs_37_all_searches': top10_turnover(test, score37, score40),
        'artifacts': {'submission_csv': output_csv.name},
        'stepik_package_created': False,
    }
    (args.output_dir / 'diagnostics.json').write_text(
        json.dumps(diagnostics, indent=2) + '\n', encoding='utf-8',
    )
    print(json.dumps(diagnostics, indent=2), flush=True)


if __name__ == '__main__':
    main()
