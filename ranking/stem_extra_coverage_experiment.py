"""Evaluate extra query-token stem coverage as experiment 32."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import nltk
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
from ranking.stem_extra_coverage import FEATURE, nltk_version, stem_extra_features

CANDIDATE = '32_stem_extra_coverage'
COMPANION = 'v06'
POSITION_MATCH = '27-position-match'
EXPERIMENT_26 = '26-lexical-recency-blend'
IDCG_DIR = EXPERIMENTS / '06-idcg'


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

    def isatty(self):
        return any(getattr(stream, 'isatty', lambda: False)() for stream in self.streams)

    @property
    def encoding(self):
        return getattr(self.streams[0], 'encoding', 'utf-8')


def prepare_days(data):
    raw = load(data / 'train.csv.gz')
    corpus = title_corpus(raw)
    print('Preparing numeric, text-match, stem-extra-coverage features', flush=True)
    source = prepare(raw, corpus).hstack(stem_extra_features(raw))
    by_day = {}
    for day in sorted(source['day'].unique()):
        print(f'Preparing historical features for day {day}', flush=True)
        by_day[day] = as_of(source.filter(pl.col('day') == day), source.filter(pl.col('day') < day))
    return source, by_day, corpus


def coverage_diagnostics(valid, predictions):
    values = valid[FEATURE].to_numpy()
    groups, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    contact = np.maximum.reduceat(labels, starts) == 3
    minima = np.minimum.reduceat(values, starts)
    maxima = np.maximum.reduceat(values, starts)
    nonzero_search = maxima > 0
    varying = maxima > minima
    active_varying = active & varying
    scores = {
        'v08': predictions['v08'].to_numpy(),
        CANDIDATE: predictions[CANDIDATE].to_numpy(),
    }
    result = {
        'rows': int(len(values)), 'nonzero_rows': int((values > 0).sum()),
        'nonzero_row_share': float((values > 0).mean()) if len(values) else 0.0,
        'searches': int(len(groups)), 'searches_with_nonzero': int(nonzero_search.sum()),
        'search_share_with_nonzero': float(nonzero_search.mean()) if len(groups) else 0.0,
        'varying_searches': int(varying.sum()),
        'varying_search_share': float(varying.mean()) if len(groups) else 0.0,
        'active_varying_searches': int(active_varying.sum()),
        'contact_varying_searches': int((active_varying & contact).sum()),
        'ndcg_active_varying': {},
    }
    for name, score in scores.items():
        per_search = dcg(score) / np.where(active, ideal, 1)
        result['ndcg_active_varying'][name] = (
            float(per_search[active_varying].mean()) if active_varying.any() else None
        )
    return result


def split_frames(source, by_day, day, gap):
    cutoff = day - gap
    train = pl.concat([frame for d, frame in by_day.items() if d < cutoff])
    valid = by_day[day]
    if gap:
        valid = as_of(source.filter(pl.col('day') == day), source.filter(pl.col('day') < cutoff))
    return train, valid


def predict_split(source, by_day, cached_previous, controls, day, gap):
    train, valid = split_frames(source, by_day, day, gap)
    require_alignment(valid, cached_previous)
    print('  Shared v06 branch', flush=True)
    base_train = select_features(train.drop(FEATURE), 'v08')
    base_valid = select_features(valid.drop(FEATURE), 'v08')
    poisson = poisson_predictions(base_train, base_valid, modes=('all', 'idcg'))
    companion = dict(variants(cached_previous))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
    if not np.array_equal(companion, controls[COMPANION].to_numpy()):
        raise ValueError(f'Computed v06 differs from experiment 27 for day {day}, gap {gap}')
    print('  CatBoost v08 + stem_extra_coverage (32)', flush=True)
    rank = catboost_scores(train, valid)[160]
    return controls.with_columns(pl.Series(CANDIDATE, .75 * rank + .25 * companion)), valid


def export_predictions(data, output, source, by_day, corpus):
    train = pl.concat(list(by_day.values()))
    raw_test = load(data / 'test.csv.gz')
    valid = prepare(raw_test, corpus).hstack(stem_extra_features(raw_test))
    valid = as_of(valid, source)
    schema = {key: pl.String for key in KEYS}
    sample = pl.read_csv(data / 'sample_submission.csv', schema_overrides=schema).select(KEYS)
    order = sample.with_row_index('original_order').sort(KEYS)
    companion = pl.read_csv(IDCG_DIR / 'submission-idcg.csv', schema_overrides=schema).sort(KEYS)
    if (sample.n_unique() != sample.height
            or not companion.select(KEYS).equals(order.select(KEYS))
            or not valid.select(KEYS).equals(order.select(KEYS))):
        raise ValueError('Test candidate keys differ or repeat')
    base = companion['score'].to_numpy()
    if not np.isfinite(base).all():
        raise ValueError('Non-finite v06 test scores')
    rank = catboost_scores(train, valid)[160]
    score = .75 * rank + .25 * base
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test scores')
    output_predictions = order.with_columns(pl.Series('score', score)).sort('original_order').select(KEYS + ['score'])
    write_packed_predictions(data, output, output_predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / POSITION_MATCH)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from controls and previous predictions')
    if nltk_version() != '3.9.2':
        raise RuntimeError(f'Expected frozen NLTK 3.9.2, got {nltk_version()}')
    args.output.mkdir(parents=True, exist_ok=True)
    log = (args.output / 'train.log').open('a')
    sys.stdout = Tee(sys.__stdout__, log)
    print(f'NLTK={nltk.__version__}; RussianStemmer; row-local feature={FEATURE}', flush=True)
    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], COMPANION),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        EXPERIMENT_26: ('26_blend',),
        POSITION_MATCH: ('27_position_match',),
    })
    prepared = prepare_days(args.data)
    metrics_path = args.output / 'metrics.jsonl'
    records, deltas = [], {}
    with metrics_path.open('w') as metrics_log:
        for day, gap in SPLITS:
            print(f'Evaluating day {day}, gap {gap}', flush=True)
            name = f'validation-day-{day}-gap-{gap}.parquet'
            checkpoint = args.output / name
            cached = pl.read_parquet(args.previous / name)
            controls = pl.read_parquet(args.controls / name)
            require_alignment(controls, cached)
            if checkpoint.exists():
                predictions = pl.read_parquet(checkpoint)
                require_alignment(predictions, cached)
                _, valid = split_frames(prepared[0], prepared[1], day, gap)
                require_alignment(valid, cached)
                if not predictions.select(controls.columns).equals(controls):
                    raise ValueError(f'Checkpoint controls differ for day {day}, gap {gap}')
            else:
                predictions, valid = predict_split(*prepared[:2], cached, controls, day, gap)
            record, delta = evaluate(
                predictions, expected_by_split[day, gap], day, gap,
                candidate=CANDIDATE, parents=None,
            )
            record['stem_coverage'] = coverage_diagnostics(valid, predictions)
            if not checkpoint.exists():
                temporary = checkpoint.with_suffix('.parquet.tmp')
                predictions.write_parquet(temporary)
                temporary.replace(checkpoint)
            records.append(record)
            deltas[day, gap] = delta
            metrics_log.write(json.dumps(record) + '\n')
            metrics_log.flush()
            print(json.dumps(record), flush=True)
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
    sys.stdout = sys.__stdout__
    log.close()


if __name__ == '__main__':
    main()
