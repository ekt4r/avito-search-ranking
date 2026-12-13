"""Evaluate and materialize direct pCTR blends without changing older submissions."""
import argparse
import json
from pathlib import Path

from ranking.improvements import (
    as_of, baseline_columns, evaluator, fit_predict, load, np, pl, prepare, sizes, standardized,
)

WEIGHTS = [0, .05, .1, .2, .3, .5, 1]
SPLITS = [(2, 0), (3, 0), (4, 0), (4, 3)]
KEYS = ['search_id', 'item_id']

def scores_by_query(frame, weight):
    groups = sizes(frame)
    ensemble = frame['score'].to_numpy()
    pctr = frame['pctr'].to_numpy().astype(np.float64)
    if not np.isfinite(pctr).all():
        finite = np.isfinite(pctr)
        pctr = np.where(finite, pctr, np.min(pctr[finite], initial=0))
    if weight == 1:
        return pctr
    return (1 - weight) * ensemble + weight * standardized(pctr, groups)

def validation_scores(frame, day, gap):
    cutoff = day - gap
    history = frame.filter(pl.col('day') < cutoff)
    train = pl.concat([
        as_of(history.filter(pl.col('day') == d), history.filter(pl.col('day') < d))
        for d in sorted(history['day'].unique())
    ])
    valid = as_of(frame.filter(pl.col('day') == day), history)
    y = train['target'].to_numpy()
    groups = sizes(valid)
    rank = fit_predict(baseline_columns(train), baseline_columns(valid), 'lambdarank', 11)
    poisson = fit_predict(train, valid, 'poisson', 68)
    active = fit_predict(train, valid, 'binary', 68, target=y > 0)
    contact = fit_predict(train, valid, 'binary', 45, mask=y > 0, target=y == 3)
    hurdle = np.log(active.clip(1e-12)) + np.log1p(2 * contact)
    score = sum(w * standardized(pred, groups) for w, pred in [
        (.2, rank), (.6, poisson), (.2, hurdle)
    ])
    return valid.select(KEYS + ['pctr', 'target']).with_columns(pl.Series('score', score))

def metrics(frame):
    groups = sizes(frame)
    y = frame['target'].to_numpy()
    starts = np.r_[0, np.cumsum(groups[:-1])]
    contacts = np.maximum.reduceat(y, starts) == 3
    segments = {
        'all': np.ones(len(groups), dtype=bool),
        'contact': contacts,
        'up_to_20': groups <= 20,
        '21_to_50': (groups > 20) & (groups <= 50),
        'over_50': groups > 50,
    }
    out = {}
    predictions = {weight: scores_by_query(frame, weight) for weight in WEIGHTS}
    for name, selected in segments.items():
        rows = np.repeat(selected, groups)
        metric = evaluator(y[rows], groups[selected])
        out[name] = {str(w): float(metric(score[rows])) for w, score in predictions.items()}
    return out

def validate(data, output):
    frame = None
    with (output / 'metrics.jsonl').open('w') as log:
        for day, gap in SPLITS:
            cache = output / f'validation-day-{day}-gap-{gap}.parquet'
            if cache.exists():
                valid = pl.read_parquet(cache)
            else:
                if frame is None:
                    frame = prepare(load(data / 'train.csv.gz'))
                valid = validation_scores(frame, day, gap)
                valid.write_parquet(cache)
            result = json.dumps({'day': day, 'gap': gap, 'metrics': metrics(valid)})
            print(result, flush=True)
            log.write(result + '\n')
            log.flush()

def export(data, source, output, weight):
    pctr = pl.read_csv(data / 'test.csv.gz', columns=KEYS + ['pctr'],
                       schema_overrides={'pctr': pl.Float32})
    scores = pl.read_csv(source)
    merged = scores.join(pctr, on=KEYS, how='left', validate='1:1', maintain_order='left')
    ordered = merged.with_row_index('original_order').sort(KEYS)
    ranked = ordered.with_columns(pl.Series('score', scores_by_query(ordered, weight)))
    result = ranked.sort('original_order').select(KEYS + ['score'])
    if len(result) != len(pctr) or not result['score'].is_finite().all():
        raise ValueError('Invalid test scores')
    with output.open('xb') as file:
        result.write_csv(file)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--weight', type=float, choices=WEIGHTS)
    args = parser.parse_args()
    if args.source is None:
        validate(args.data, args.output)
    else:
        if args.weight is None:
            parser.error('--source requires --weight')
        export(args.data, args.source, args.output, args.weight)

if __name__ == '__main__':
    main()
