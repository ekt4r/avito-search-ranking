"""Test normalized text and gaps to leading candidates."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

from ranking.pctr_blend import KEYS, SPLITS, scores_by_query
from ranking.improvements import (
    as_of, evaluator, fit_predict, load, np, pl, prepare, sizes, standardized, title_corpus,
)

MODEL = re.compile(r'(?<!\w)([a-zа-я]{1,5})[\s\-‐–]*(\d{1,5})(?!\d)', re.I)
DIMENSION = re.compile(r'(?<!\d)(\d+(?:[.,]\d+)?)[\s]*[xх×*][\s]*(\d+(?:[.,]\d+)?)', re.I)
NUMBER = re.compile(r'\d+(?:[.,]\d+)?')
LOOKALIKES = str.maketrans('авекмнорстух', 'abekmhopctyx')

@lru_cache(maxsize=180000)
def attributes(text):
    text = (text or '').lower()
    models = frozenset(a.translate(LOOKALIKES) + b for a, b in MODEL.findall(text))
    dimensions = frozenset(tuple(sorted((a.replace(',', '.'), b.replace(',', '.'))))
                           for a, b in DIMENSION.findall(text))
    numbers = frozenset(x.replace(',', '.') for x in NUMBER.findall(text))
    return models, dimensions, numbers

def add_features(raw, corpus):
    table = np.empty((len(raw), 6), dtype=np.float32)
    for i, (query, title) in enumerate(zip(raw['query'], raw['title'])):
        q, t = attributes(query), attributes(title)
        table[i] = [len(qj & tj) / max(len(qj), 1) for qj, tj in zip(q, t)] + [
            len(qj - tj) for qj, tj in zip(q, t)
        ]
    names = ['match_model', 'match_dimension', 'match_number',
             'missing_model', 'missing_dimension', 'missing_number']
    frame = prepare(raw, corpus).hstack(pl.DataFrame(table, schema=names))
    return frame.with_columns(
        *[(pl.col(col).max().over('search_id') - pl.col(col)).alias('gap_' + col)
          for col in ['bm25', 'pctr', 'trigram_coverage', 'match_number']],
        (pl.col('pctr').sort(descending=True).get(1, null_on_oob=True).over('search_id')
         - pl.col('pctr')).alias('gap_pctr_second'),
    )

def build_train(frame, cutoff):
    past = frame.filter(pl.col('day') < cutoff)
    return past, pl.concat([
        as_of(past.filter(pl.col('day') == d), past.filter(pl.col('day') < d))
        for d in sorted(past['day'].unique())
    ])

def predict(train, valid, variant):
    names = train.columns
    drop = {
        'text': [c for c in names if c.startswith('gap_')],
        'gaps': [c for c in names if c.startswith(('match_', 'missing_'))],
        'both': [],
    }[variant]
    return standardized(fit_predict(train.drop(drop), valid.drop(drop), 'poisson', 68), sizes(valid))

def measure(frame, previous, day, gap):
    past, train = build_train(frame, day - gap)
    valid = as_of(frame.filter(pl.col('day') == day), past)
    if not valid.select(KEYS).equals(previous.select(KEYS)):
        raise ValueError('Validation candidate keys differ')
    group_sizes = sizes(valid)
    labels = valid['target'].to_numpy()
    evaluate = evaluator(labels, group_sizes)
    selected_groups = np.maximum.reduceat(labels, np.r_[0, np.cumsum(group_sizes[:-1])]) == 3
    selected_rows = np.repeat(selected_groups, group_sizes)
    evaluate_contacts = evaluator(labels[selected_rows], group_sizes[selected_groups])
    base = scores_by_query(previous, .1)
    results = {'baseline': [float(evaluate(base)), float(evaluate_contacts(base[selected_rows]))]}
    for variant in ['text', 'gaps', 'both']:
        candidate = predict(train, valid, variant)
        for weight in [.25, .5]:
            score = (1 - weight) * base + weight * candidate
            results[f'{variant}-{weight}'] = [
                float(evaluate(score)), float(evaluate_contacts(score[selected_rows]))
            ]
    return dict(day=day, gap=gap, metrics=results)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--candidate')
    args = parser.parse_args()
    raw = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw)
    frame = add_features(raw, corpus)
    del raw
    if args.candidate is None:
        with (args.output / 'metrics.jsonl').open('x') as out:
            for day, gap in SPLITS:
                previous = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
                result = json.dumps(measure(frame, previous, day, gap))
                print(result, flush=True)
                out.write(result + '\n')
                out.flush()
        return
    variant, share = args.candidate.split('-')
    weight = float(share)
    past, train = build_train(frame, int(frame['day'].max()) + 1)
    test = as_of(add_features(load(args.data / 'test.csv.gz'), corpus), past)
    del frame, past
    candidate = predict(train, test, variant)
    base = pl.read_csv(args.previous)
    ordered = base.sort(KEYS)
    if not test.select(KEYS).equals(ordered.select(KEYS)):
        raise ValueError('Test candidate keys differ')
    scores = (1 - weight) * ordered['score'].to_numpy() + weight * candidate
    output = base.select(KEYS).join(ordered.select(KEYS).with_columns(pl.Series('score', scores)),
                                   on=KEYS, how='left', validate='1:1', maintain_order='left')
    if not output['score'].is_finite().fill_null(False).all():
        raise ValueError('Missing or non-finite score')
    with args.output.open('xb') as out:
        output.write_csv(out)

if __name__ == '__main__':
    main()
