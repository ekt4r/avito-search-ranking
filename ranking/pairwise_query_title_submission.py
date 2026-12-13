"""Fit experiment 37 on all train rows and blend its margin with #34 test scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ranking.improvements import load
from ranking.pctr_blend import KEYS
from ranking.pairwise_query_title import (
    fit_prepared_pairwise_ranker, make_hasher, predict_standardized,
    prepare_pairwise_training,
)

DEFAULT_DATA = Path('DS Bootcamp Classic ML + LLM 27w1')
DEFAULT_BASELINE = Path('experiments/34-peer-title-similarity/submission-34.csv')
DEFAULT_OUTPUT = Path('experiments/37-pairwise-query-title/full-test')
MIX_WEIGHT = 0.10


def require_same_keys(test: pl.DataFrame, baseline: pl.DataFrame, sample: pl.DataFrame) -> None:
    for name, frame in [('test', test), ('#34 baseline', baseline), ('sample', sample)]:
        if not set(KEYS).issubset(frame.columns):
            raise ValueError(f'{name} does not contain {KEYS}')
        if frame.select(pl.struct(KEYS).n_unique()).item() != frame.height:
            raise ValueError(f'{name} has duplicate (search_id,item_id) keys')
    test_keys = test.select(KEYS)
    for name, frame in [('#34 baseline', baseline), ('sample', sample)]:
        if frame.height != test.height or not frame.select(KEYS).sort(KEYS).equals(test_keys):
            raise ValueError(f'{name} keys do not exactly match test')


def top10_turnover(test: pl.DataFrame, first: np.ndarray, second: np.ndarray) -> float:
    search_ids = test['search_id'].to_numpy()
    item_ids = test['item_id'].to_numpy()
    starts = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1]
    stops = np.r_[starts[1:], len(search_ids)]
    changed = np.empty(len(starts), dtype=np.float64)
    for index, (start, stop) in enumerate(zip(starts, stops)):
        first_top = np.lexsort((item_ids[start:stop], -first[start:stop]))[:min(10, stop - start)]
        second_top = np.lexsort((item_ids[start:stop], -second[start:stop]))[:min(10, stop - start)]
        changed[index] = 1 - len(set(first_top.tolist()) & set(second_top.tolist())) / max(
            1, min(10, stop - start)
        )
    return float(changed.mean()) if len(changed) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = load(args.data / 'train.csv.gz').sort(KEYS)
    test = load(args.data / 'test.csv.gz').sort(KEYS)
    baseline = pl.read_csv(args.baseline, schema_overrides={
        'search_id': pl.String, 'item_id': pl.String, 'score': pl.Float64,
    }).sort(KEYS)
    sample = pl.read_csv(args.data / 'sample_submission.csv', schema_overrides={
        'search_id': pl.String, 'item_id': pl.String,
    }).sort(KEYS)
    require_same_keys(test, baseline, sample)
    if not np.isfinite(baseline['score'].to_numpy()).all():
        raise ValueError('#34 baseline contains non-finite scores')

    print(f'Preparing full-train pairwise preferences: {train.height:,} rows', flush=True)
    matrix, winners, losers, audit = prepare_pairwise_training(train)
    if not len(winners):
        raise ValueError('No non-zero pairwise preferences in full train')
    print(json.dumps({
        'sampled_preference_pairs': audit['sampled_preference_pairs'],
        'zero_difference_pairs_skipped': audit['zero_difference_pairs_skipped'],
        'effective_preference_pairs': audit['effective_preference_pairs'],
        'symmetric_training_rows': audit['symmetric_training_rows'],
        'training_nnz': audit['training_nnz'],
    }), flush=True)
    model, model_info = fit_prepared_pairwise_ranker(matrix)
    if model is None:
        raise ValueError('Pairwise model was not fit')
    model_state = (make_hasher(), model)

    print(f'Predicting pairwise margins for {test.height:,} test rows', flush=True)
    z_margin = predict_standardized(model_state, test)
    score34 = baseline['score'].to_numpy().astype(np.float64, copy=False)
    score37 = score34 + MIX_WEIGHT * z_margin
    if not np.isfinite(z_margin).all() or not np.isfinite(score37).all():
        raise ValueError('Candidate scores contain non-finite values')

    submission34 = test.select(KEYS).with_columns(pl.Series('score', score34))
    submission37 = test.select(KEYS).with_columns(pl.Series('score', score37))
    path34 = args.output_dir / 'submission-34.csv'
    path37 = args.output_dir / 'submission-37.csv'
    submission34.write_csv(path34)
    submission37.write_csv(path37)

    search_ids = test['search_id'].to_numpy()
    starts = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1]
    stops = np.r_[starts[1:], len(test)]
    varying_searches = sum(
        np.unique(z_margin[start:stop]).size > 1 for start, stop in zip(starts, stops)
    )

    diagnostics = {
        'rows_train': train.height,
        'rows_test': test.height,
        'pair_sampling': audit,
        'model': model_info,
        'mix_weight': MIX_WEIGHT,
        'finite_scores': True,
        'test_searches': int(len(starts)),
        'test_searches_with_varying_margin': int(varying_searches),
        'test_rows_with_nonzero_margin': int(np.count_nonzero(z_margin)),
        'test_top10_turnover_vs_34_all_searches': top10_turnover(test, score34, score37),
        'artifacts': {'baseline_csv': path34.name, 'candidate_csv': path37.name},
    }
    (args.output_dir / 'diagnostics.json').write_text(
        json.dumps(diagnostics, indent=2) + '\n', encoding='utf-8'
    )
    print(json.dumps(diagnostics, indent=2), flush=True)


if __name__ == '__main__':
    main()
