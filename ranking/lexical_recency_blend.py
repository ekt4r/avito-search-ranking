"""Evaluate the fixed 50:50 blend of experiments 20b and 23."""
import argparse
import json
from pathlib import Path

import polars as pl

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, LABELS, RECENCY, evaluate, export_predictions,
    read_controls, require_alignment, summarize,
)
from ranking.history_features import lexical, select_features
from ranking.idcg_poisson import predict as poisson_predictions
from ranking.improvements import as_of, load, prepare, title_corpus
from ranking.pctr_blend import SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import catboost_scores

LEXICAL = '23_lexical'
CANDIDATE = '26_blend'
PARENTS = (RECENCY, LEXICAL)
FEATURES_DIR = EXPERIMENTS / '20-23-features'


def prepare_days(data):
    raw = load(data / 'train.csv.gz')
    corpus = title_corpus(raw)
    lex_corpus = title_corpus(raw.filter(pl.col('day') == raw['day'].min()))
    source = prepare(raw, corpus).hstack(lexical(raw, lex_corpus))
    del raw
    by_day = {}
    for day in sorted(source['day'].unique()):
        print(f'Preparing lexical features for day {day}', flush=True)
        by_day[day] = as_of(source.filter(pl.col('day') == day), source.filter(pl.col('day') < day))
    return source, by_day


def predict_split(source, by_day, cached, controls, day, gap):
    cutoff = day - gap
    train = pl.concat([frame for d, frame in by_day.items() if d < cutoff])
    valid = by_day[day]
    if gap:
        valid = as_of(source.filter(pl.col('day') == day), source.filter(pl.col('day') < cutoff))
    require_alignment(valid, cached)

    print('  Shared Poisson branch (06)', flush=True)
    poisson = poisson_predictions(select_features(train, 'v08'), select_features(valid, 'v08'))
    companion = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
    print('  CatBoost lexical (23)', flush=True)
    score = .75 * catboost_scores(train, valid)[160] + .25 * companion
    return controls.with_columns(pl.Series(LEXICAL, score)).with_columns(
        (.5 * pl.col(RECENCY) + .5 * pl.col(LEXICAL)).alias(CANDIDATE)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / '25-finalist-blend')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from the input directories')
    args.output.mkdir(parents=True, exist_ok=True)
    expected_by_split = read_controls(CONTROLS | {'20-23-features': (RECENCY, LEXICAL)})
    prepared = None
    records, deltas = [], {}
    for day, gap in SPLITS:
        print(f'Evaluating day {day}, gap {gap}', flush=True)
        expected = expected_by_split[day, gap]
        name = f'validation-day-{day}-gap-{gap}.parquet'
        checkpoint = args.output / name
        cached = pl.read_parquet(args.previous / name)
        control_columns = LABELS + [name for name in expected if name != LEXICAL]
        controls = pl.read_parquet(args.controls / name, columns=control_columns)
        require_alignment(controls, cached)
        if checkpoint.exists():
            predictions = pl.read_parquet(checkpoint)
            if not predictions.select(control_columns).equals(controls):
                raise ValueError(f'Checkpoint controls differ for day {day}, gap {gap}')
        else:
            if prepared is None:
                prepared = prepare_days(args.data)
            predictions = predict_split(*prepared, cached, controls, day, gap)
        record, delta = evaluate(predictions, expected, day, gap, candidate=CANDIDATE, parents=PARENTS)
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
    if summary['accepted']:
        export_predictions(args.data, args.output, (
            FEATURES_DIR / 'submission-history-recency.csv', FEATURES_DIR / 'submission-lexical.csv',
        ))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
