"""Evaluate experiment 29's one-sided accessory/product role mismatch feature."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, LABELS, evaluate, read_controls, require_alignment,
    summarize, write_packed_predictions,
)
from ranking.history_features import select_features
from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import as_of, load, prepare, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import catboost_scores
from ranking.role_mismatch import FEATURE, role_mismatch_features

CANDIDATE = '29_role_mismatch'
COMPANION = 'v06'
POSITION_MATCH = '27-position-match'
EXPERIMENT_26 = '26-lexical-recency-blend'
IDCG_DIR = EXPERIMENTS / '06-idcg'


def prepare_days(data):
    raw = load(data / 'train.csv.gz')
    corpus = title_corpus(raw)
    print('Preparing numeric, text-match, and role-mismatch features', flush=True)
    source = prepare(raw, corpus).hstack(role_mismatch_features(raw))
    by_day = {}
    for day in sorted(source['day'].unique()):
        print(f'Preparing historical features for day {day}', flush=True)
        by_day[day] = as_of(source.filter(pl.col('day') == day), source.filter(pl.col('day') < day))
    return source, by_day, corpus


def split_frames(source, by_day, day, gap):
    cutoff = day - gap
    train = pl.concat([frame for d, frame in by_day.items() if d < cutoff])
    valid = by_day[day]
    if gap:
        valid = as_of(source.filter(pl.col('day') == day), source.filter(pl.col('day') < cutoff))
    return train, valid


def coverage_diagnostics(valid, predictions):
    flags = valid[FEATURE].to_numpy().astype(bool)
    groups, starts, _, dcg, ideal = group_data(valid)
    group_flag_min = np.minimum.reduceat(flags.astype(np.uint8), starts).astype(bool)
    group_flag_max = np.maximum.reduceat(flags.astype(np.uint8), starts).astype(bool)
    varying = group_flag_min != group_flag_max
    active = ideal > 0
    contact = np.maximum.reduceat(valid['target'].to_numpy(), starts) == 3
    candidate = dcg(predictions[CANDIDATE].to_numpy()) / np.where(active, ideal, 1)
    v08 = dcg(predictions['v08'].to_numpy()) / np.where(active, ideal, 1)
    active_varying = active & varying
    contact_varying = active_varying & contact
    return {
        'rows': int(len(flags)),
        'marked_rows': int(flags.sum()),
        'marked_row_share': float(flags.mean()) if len(flags) else 0.0,
        'searches': int(len(groups)),
        'searches_with_marked_row': int(group_flag_max.sum()),
        'search_share_with_marked_row': float(group_flag_max.mean()) if len(groups) else 0.0,
        'varying_searches': int(varying.sum()),
        'varying_search_share': float(varying.mean()) if len(groups) else 0.0,
        'active_varying_searches': int(active_varying.sum()),
        'contact_varying_searches': int(contact_varying.sum()),
        'active_varying_ndcg_v08': float(v08[active_varying].mean()) if active_varying.any() else None,
        'active_varying_ndcg_29': float(candidate[active_varying].mean()) if active_varying.any() else None,
    }


def predict_split(train, valid, cached_previous, controls, day, gap):
    require_alignment(valid, cached_previous)
    print('  Shared Poisson branch (06)', flush=True)
    base_train = select_features(train.drop(FEATURE), 'v08')
    base_valid = select_features(valid.drop(FEATURE), 'v08')
    poisson = poisson_predictions(base_train, base_valid, modes=('all', 'idcg'))
    companion = dict(variants(cached_previous))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
    if not np.array_equal(companion, controls[COMPANION].to_numpy()):
        raise ValueError(f'Computed v06 differs from experiment 27 for day {day}, gap {gap}')
    print('  CatBoost v08 + role_mismatch (29)', flush=True)
    rank = catboost_scores(train, valid)[160]
    score = .75 * rank + .25 * companion
    return controls.with_columns(pl.Series(CANDIDATE, score))


def export_predictions(data, output, source, by_day, corpus):
    """Export accepted local CSV/TXT predictions only."""
    train = pl.concat(list(by_day.values()))
    raw_test = load(data / 'test.csv.gz')
    valid = prepare(raw_test, corpus).hstack(role_mismatch_features(raw_test))
    valid = as_of(valid, source)

    schema = {key: pl.String for key in KEYS}
    sample = pl.read_csv(data / 'sample_submission.csv', schema_overrides=schema).select(KEYS)
    order = sample.with_row_index('original_order').sort(KEYS)
    companion = pl.read_csv(IDCG_DIR / 'submission-idcg.csv', schema_overrides=schema).sort(KEYS)
    if (sample.n_unique() != sample.height
            or not companion.select(KEYS).equals(order.select(KEYS))
            or not valid.select(KEYS).equals(order.select(KEYS))):
        raise ValueError('Test candidate keys differ or repeat')
    companion_score = companion['score'].to_numpy()
    if not np.isfinite(companion_score).all():
        raise ValueError('Non-finite v06 test scores')
    rank = catboost_scores(train, valid)[160]
    score = .75 * rank + .25 * companion_score
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test scores')
    predictions = order.with_columns(pl.Series('score', score)).sort('original_order').select(KEYS + ['score'])
    write_packed_predictions(data, output, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / POSITION_MATCH)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from the input directories')
    args.output.mkdir(parents=True, exist_ok=True)

    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], COMPANION),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        EXPERIMENT_26: ('26_blend',),
        POSITION_MATCH: ('27_position_match',),
    })
    prepared = None
    records, deltas = [], {}
    for day, gap in SPLITS:
        print(f'Evaluating day {day}, gap {gap}', flush=True)
        expected = expected_by_split[day, gap]
        name = f'validation-day-{day}-gap-{gap}.parquet'
        checkpoint = args.output / name
        cached_previous = pl.read_parquet(args.previous / name)
        controls = pl.read_parquet(args.controls / name)
        require_alignment(controls, cached_previous)
        if prepared is None:
            prepared = prepare_days(args.data)
        source, by_day, _ = prepared
        train, valid = split_frames(source, by_day, day, gap)
        require_alignment(valid, cached_previous)
        if checkpoint.exists():
            predictions = pl.read_parquet(checkpoint)
            if not predictions.select(controls.columns).equals(controls):
                raise ValueError(f'Checkpoint controls differ for day {day}, gap {gap}')
        else:
            predictions = predict_split(train, valid, cached_previous, controls, day, gap)
        record, delta = evaluate(
            predictions, expected, day, gap, candidate=CANDIDATE, parents=None
        )
        record['role_mismatch_coverage'] = coverage_diagnostics(valid, predictions)
        if not checkpoint.exists():
            temporary = checkpoint.with_suffix('.parquet.tmp')
            predictions.write_parquet(temporary)
            temporary.replace(checkpoint)
        records.append(record)
        deltas[day, gap] = delta
        print(json.dumps(record), flush=True)

    with (args.output / 'metrics.jsonl').open('w') as log:
        for record in records:
            print(json.dumps(record), file=log)
    summary = summarize(records, deltas, candidate=CANDIDATE)
    summary['criteria'] = {
        'mean_ndcg_above_26': summary['mean_days_2_4'][CANDIDATE]['ndcg'] > 0.30154824966988364,
        'contact_ndcg_at_least_20b': summary['mean_days_2_4'][CANDIDATE]['contact_ndcg'] >= 0.37211938186230703,
        'gap_ndcg_at_least_20b': summary['gap_day_4'][CANDIDATE]['ndcg'] >= 0.2960029358498475,
    }
    summary['accepted'] = all(summary['criteria'].values())
    if summary['accepted']:
        export_predictions(args.data, args.output, *prepared)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
