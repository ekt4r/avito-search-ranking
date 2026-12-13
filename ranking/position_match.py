"""Evaluate the effect of exact token positions on the version-15 ranker."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import polars as pl

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, LABELS, evaluate, read_controls, require_alignment,
    summarize, write_packed_predictions,
)
from ranking.history_features import select_features
from ranking.idcg_poisson import predict as poisson_predictions
from ranking.improvements import as_of, load, prepare, title_corpus, tokenize
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import attach_word_history, catboost_scores, word_frames, word_matches

CANDIDATE = '27_position_match'
COMPANION = 'v06'
EXPERIMENT_26 = '26-lexical-recency-blend'
FEATURES = ['lexpos_longest_query_fraction', 'lexpos_match_density', 'lexpos_first_title_position']
MISSING = float('nan')


@lru_cache(maxsize=30_000)
def query_positions(query_tokens):
    positions = defaultdict(list)
    for index, token in enumerate(query_tokens):
        positions[token].append(index)
    return dict(positions)


def position_match(query_tokens, title_tokens):
    if not query_tokens:
        return MISSING, MISSING, MISSING
    positions = query_positions(query_tokens)
    previous_lengths = {}
    longest = 0
    matches = []
    for title_position, token in enumerate(title_tokens):
        query_indices = positions.get(token)
        if query_indices is None:
            previous_lengths = {}
            continue
        matches.append((title_position, token))
        # A run can extend only from the preceding index in both texts.
        previous_lengths = {i: previous_lengths.get(i - 1, 0) + 1 for i in query_indices}
        longest = max(longest, max(previous_lengths.values()))

    if not matches:
        return 0., MISSING, MISSING
    first = matches[0][0] / max(len(title_tokens) - 1, 1)
    distinct = len({token for _, token in matches})
    density = MISSING
    if distinct >= 2:
        min_span = len(title_tokens)
        counts = defaultdict(int)
        left = 0
        for right_position, token in matches:
            counts[token] += 1
            while len(counts) == distinct:
                left_position, left_token = matches[left]
                min_span = min(min_span, right_position - left_position + 1)
                counts[left_token] -= 1
                if counts[left_token] == 0:
                    del counts[left_token]
                left += 1
        density = distinct / min_span
    return longest / len(query_tokens), density, first


def positional_features(raw):
    values = np.empty((raw.height, len(FEATURES)), dtype=np.float32)
    for i, (query, title) in enumerate(zip(raw['query'], raw['title'])):
        values[i] = position_match(tokenize(query or ''), tokenize(title or ''))
    return pl.DataFrame(values, schema=FEATURES).with_columns(pl.col(FEATURES).fill_nan(None))


def prepare_days(data):
    raw = load(data / 'train.csv.gz')
    corpus = title_corpus(raw)
    print('Preparing numeric, text-match, and positional features', flush=True)
    numeric = prepare(raw, corpus).hstack(positional_features(raw))
    source, daily, word_past = word_frames(raw, numeric)
    del raw, numeric
    history = source.select('day', 'item_id', 'query', 'target')
    by_day = {}
    for day in sorted(source['day'].unique()):
        print(f'Preparing historical features for day {day}', flush=True)
        by_day[day] = as_of(word_past.filter(pl.col('day') == day), history.filter(pl.col('day') < day))
    return source, daily, by_day, corpus


def predict_split(source, daily, by_day, cached, controls, day, gap):
    cutoff = day - gap
    train = pl.concat([frame for d, frame in by_day.items() if d < cutoff])
    valid = by_day[day]
    if gap:
        words = attach_word_history(source.filter(pl.col('day') == day), daily, cutoff)
        valid = as_of(words, source.filter(pl.col('day') < cutoff))
    require_alignment(valid, cached)
    print('  Shared Poisson branch (06)', flush=True)
    base_train = select_features(train.drop(FEATURES), 'v08')
    base_valid = select_features(valid.drop(FEATURES), 'v08')
    poisson = poisson_predictions(base_train, base_valid, modes=('all', 'idcg'))
    companion = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
    print('  CatBoost with positional features (27)', flush=True)
    score = .75 * catboost_scores(train, valid)[160] + .25 * companion
    return controls.with_columns(pl.Series(COMPANION, companion), pl.Series(CANDIDATE, score))


def export_predictions(data, output, source, daily, by_day, corpus):
    cutoff = max(by_day) + 1
    train = pl.concat(list(by_day.values()))
    raw_test = load(data / 'test.csv.gz')
    test = prepare(raw_test, corpus).hstack(positional_features(raw_test)).with_columns(word_matches(raw_test))
    valid = as_of(attach_word_history(test, daily, cutoff), source)

    schema = {key: pl.String for key in KEYS}
    sample = pl.read_csv(data / 'sample_submission.csv', schema_overrides=schema).select(KEYS)
    order = sample.with_row_index('original_order').sort(KEYS)
    companion_path = EXPERIMENTS / '06-idcg' / 'submission-idcg.csv'
    companion = pl.read_csv(companion_path, schema_overrides=schema).sort(KEYS)
    if sample.n_unique() != sample.height or any(
        not frame.select(KEYS).equals(order.select(KEYS)) for frame in (valid, companion)
    ):
        raise ValueError('Test candidate keys differ or repeat')
    score = .75 * catboost_scores(train, valid)[160] + .25 * companion['score'].to_numpy()
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test scores')
    predictions = order.with_columns(pl.Series('score', score)).sort('original_order').select(KEYS + ['score'])
    write_packed_predictions(data, output, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / EXPERIMENT_26)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from the input directories')
    args.output.mkdir(parents=True, exist_ok=True)
    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], COMPANION),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        EXPERIMENT_26: ('26_blend',),
    })
    prepared = None
    records, deltas = [], {}
    for day, gap in SPLITS:
        print(f'Evaluating day {day}, gap {gap}', flush=True)
        expected = expected_by_split[day, gap]
        name = f'validation-day-{day}-gap-{gap}.parquet'
        checkpoint = args.output / name
        cached = pl.read_parquet(args.previous / name)
        control_columns = LABELS + [version for version in expected if version != COMPANION]
        controls = pl.read_parquet(args.controls / name, columns=control_columns)
        require_alignment(controls, cached)
        if checkpoint.exists():
            predictions = pl.read_parquet(checkpoint)
            if not predictions.select(control_columns).equals(controls):
                raise ValueError(f'Checkpoint controls differ for day {day}, gap {gap}')
        else:
            if prepared is None:
                prepared = prepare_days(args.data)
            source, daily, by_day, _ = prepared
            predictions = predict_split(source, daily, by_day, cached, controls, day, gap)
        record, delta = evaluate(predictions, expected, day, gap, candidate=CANDIDATE, parents=None)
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
        if prepared is None:
            prepared = prepare_days(args.data)
        export_predictions(args.data, args.output, *prepared)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
