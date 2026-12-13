"""Measure alternative pCTR transforms using frozen version-02 scores."""
import argparse
import json
from pathlib import Path

from ranking.pctr_blend import KEYS, SPLITS, scores_by_query
from ranking.improvements import evaluator, np, pl, sizes, standardized

def variants(frame):
    groups = sizes(frame)
    pctr = frame['pctr'].to_numpy().astype(np.float64)
    pctr = np.where(np.isfinite(pctr), pctr, 0)
    ensemble = frame['score'].to_numpy()
    rank = frame.with_columns(pl.Series('pctr_for_rank', pctr)).select(
        pl.col('pctr_for_rank').rank(method='average').over('search_id')
    ).to_series().to_numpy()
    yield 'baseline', scores_by_query(frame, .1)
    for name, transformed in [('log', np.log(pctr.clip(1e-6))), ('sqrt', np.sqrt(pctr.clip(0))),
                              ('rank', rank)]:
        signal = standardized(transformed, groups)
        for weight in [.05, .1, .2]:
            yield f'{name}-{weight}', (1 - weight) * ensemble + weight * signal

def run(previous, output):
    with output.open('x') as out:
        for day, gap in SPLITS:
            frame = pl.read_parquet(previous / f'validation-day-{day}-gap-{gap}.parquet')
            y = frame['target'].to_numpy()
            groups = sizes(frame)
            metric = evaluator(y, groups)
            contacts = np.maximum.reduceat(y, np.r_[0, np.cumsum(groups[:-1])]) == 3
            rows = np.repeat(contacts, groups)
            contact_metric = evaluator(y[rows], groups[contacts])
            result = dict(day=day, gap=gap, metrics={
                name: [float(metric(score)), float(contact_metric(score[rows]))]
                for name, score in variants(frame)
            })
            print(json.dumps(result), file=out)

def export(data, source, output, candidate):
    pctr = pl.read_csv(data / 'test.csv.gz', columns=KEYS + ['pctr'],
                       schema_overrides={'pctr': pl.Float32})
    scores = pl.read_csv(source)
    ordered = scores.with_row_index('original_order').join(
        pctr, on=KEYS, how='left', validate='1:1', maintain_order='left'
    ).sort(KEYS)
    if len(ordered) != len(pctr):
        raise ValueError('Unexpected number of test candidates')
    prediction = dict(variants(ordered))[candidate]
    result = ordered.with_columns(pl.Series('score', prediction)).sort('original_order').select(KEYS + ['score'])
    if not result['score'].is_finite().all():
        raise ValueError('Non-finite test score')
    with output.open('xb') as file:
        result.write_csv(file)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--candidate')
    args = parser.parse_args()
    if args.candidate is None:
        run(args.previous, args.output)
    else:
        export(args.data, args.source, args.output, args.candidate)

if __name__ == '__main__':
    main()
