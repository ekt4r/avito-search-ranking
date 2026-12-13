"""Compare Poisson training populations and IDCG weights on temporal splits."""
import argparse
import json
from pathlib import Path

from ranking.improvements import arrays, lgb, PARAMS, CATEGORICAL, load, np, pl, prepare, sizes, standardized, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.text_gaps import build_train
from ranking.improvements import as_of

DISCOUNT = 1 / np.log2(np.arange(2, 12))

def group_data(frame):
    groups = sizes(frame)
    starts = np.r_[0, np.cumsum(groups[:-1])]
    index = np.repeat(np.arange(len(groups)), groups)
    position = np.arange(len(frame)) - np.repeat(starts, groups)
    top = position < 10
    labels = frame['target'].to_numpy()
    def dcg(score):
        order = np.lexsort((-score, index))
        return np.bincount(index[top], weights=DISCOUNT[position[top]] * labels[order[top]],
                           minlength=len(groups))
    ideal = dcg(labels)
    return groups, starts, labels, dcg, ideal

def predict(train, valid, *, modes=('all', 'active', 'idcg')):
    x, names = arrays(train)
    vx, _ = arrays(valid)
    groups, _, y, _, ideal = group_data(train)
    active = np.repeat(ideal > 0, groups)
    divisor = np.repeat(ideal, groups)[active]
    outputs = {}
    for mode in modes:
        weight = None
        if mode == 'idcg':
            weight = 1 / divisor
            weight /= weight.mean()
        features, target = (x, y) if mode == 'all' else (x[active], y[active])
        dataset = lgb.Dataset(features, label=target, weight=weight, feature_name=names,
                              categorical_feature=CATEGORICAL)
        model = lgb.train(dict(PARAMS, objective='poisson'), dataset, num_boost_round=68)
        outputs[mode] = standardized(model.predict(vx, raw_score=True), sizes(valid))
    return outputs

def measure(train, valid, cached):
    if not valid.select(KEYS).equals(cached.select(KEYS)):
        raise ValueError('Validation candidate keys differ')
    predictions = predict(train, valid)
    base = dict(variants(cached))['sqrt-0.1']
    scores = {'v05': base, **predictions}
    for mode in ('active', 'idcg'):
        for share in (.27, .54):
            scores[f'{mode}-{share}'] = base + share * (predictions[mode] - predictions['all'])
    _, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    count = np.add.reduceat(labels > 0, starts)
    has_contact = np.maximum.reduceat(labels, starts) == 3
    segments = {'all': active, 'one_action': count == 1, 'multiple_actions': count > 1,
                'contact': has_contact}
    ndcg = {name: dcg(score) / np.where(active, ideal, 1) for name, score in scores.items()}
    rng = np.random.default_rng(42)
    bootstrap = rng.integers(0, active.sum(), size=(1000, active.sum()), dtype=np.int32)
    return {
        'counts': {name: int(mask.sum()) for name, mask in segments.items()},
        'metrics': {name: {segment: float(values[mask].mean()) for segment, mask in segments.items()}
                    for name, values in ndcg.items()},
        'delta_ci95': {name: np.quantile((values[active] - ndcg['v05'][active])[bootstrap].mean(axis=1),
                                       [.025, .975]).tolist()
                       for name, values in ndcg.items() if name != 'v05'},
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', choices=['active-0.27', 'active-0.54', 'idcg-0.27', 'idcg-0.54'])
    args = parser.parse_args()
    raw = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw)
    frame = prepare(raw, corpus)
    del raw
    if args.candidate:
        mode, share = args.candidate.split('-')
        past, train = build_train(frame, int(frame['day'].max()) + 1)
        test = as_of(prepare(load(args.data / 'test.csv.gz'), corpus), past)
        base = pl.read_csv(args.previous).with_row_index('original_order').sort(KEYS)
        if not base.select(KEYS).equals(test.select(KEYS)):
            raise ValueError('Test candidate keys differ')
        pred = predict(train, test)
        score = base['score'].to_numpy() + float(share) * (pred[mode] - pred['all'])
        if not np.isfinite(score).all():
            raise ValueError('Non-finite test score')
        with args.output.open('xb') as out:
            base.with_columns(pl.Series('score', score)).sort('original_order').select(
                KEYS + ['score']
            ).write_csv(out)
        return
    with args.output.open('x') as out:
        for day, gap in SPLITS:
            past, train = build_train(frame, day - gap)
            valid = as_of(frame.filter(pl.col('day') == day), past)
            cached = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            row = dict(day=day, gap=gap, **measure(train, valid, cached))
            print(json.dumps(row), file=out, flush=True)
            print(day, gap, {name: v['all'] for name, v in row['metrics'].items()}, flush=True)

if __name__ == '__main__':
    main()
