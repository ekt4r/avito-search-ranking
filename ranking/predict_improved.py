"""Refit the chosen variant on every training day and export test scores."""
import argparse
from pathlib import Path

from ranking.improvements import (
    as_of, baseline_columns, fit_predict, load, np, pl, prepare, sizes,
    standardized, title_corpus,
)

KEYS = ['search_id', 'item_id']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=['extended', 'separate_contact', 'blend'], required=True)
    args = parser.parse_args()
    raw_train = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw_train)
    frame = prepare(raw_train, corpus)
    del raw_train
    train = pl.concat([
        as_of(frame.filter(pl.col('day') == day), frame.filter(pl.col('day') < day))
        for day in sorted(frame['day'].unique())
    ])
    test = as_of(prepare(load(args.data / 'test.csv.gz'), corpus), frame)
    del frame
    groups = sizes(test)
    rank = standardized(fit_predict(
        baseline_columns(train), baseline_columns(test), 'lambdarank', 11,
    ), groups)
    scores = .2 * rank
    if args.variant in ('extended', 'blend'):
        poisson = standardized(fit_predict(train, test, 'poisson', 68), groups)
        scores += (.6 if args.variant == 'blend' else .8) * poisson
    if args.variant in ('separate_contact', 'blend'):
        target = train['target'].to_numpy()
        active = fit_predict(train, test, 'binary', 68, target=target > 0)
        conditional = fit_predict(train, test, 'binary', 45, mask=target > 0, target=target == 3)
        hurdle = standardized(np.log(active.clip(1e-12)) + np.log1p(2 * conditional), groups)
        scores += (.2 if args.variant == 'blend' else .8) * hurdle
    sample = pl.read_csv(args.data / 'sample_submission.csv', schema_overrides=dict.fromkeys(KEYS, pl.String))
    predictions = test.select(KEYS).with_columns(pl.Series('score', scores))
    output = sample.select(KEYS).join(predictions, on=KEYS, how='left', validate='1:1', maintain_order='left')
    if len(output) != len(test) or not output['score'].is_finite().fill_null(False).all():
        raise ValueError('Missing test predictions or non-finite scores')
    with args.output.open('xb') as file:
        output.write_csv(file)
    print(f'{args.output} — {len(output):,} проверенных пар')

if __name__ == '__main__':
    main()
