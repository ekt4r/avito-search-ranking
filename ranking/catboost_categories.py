"""Compare CatBoostRanker with the IDCG ensemble on frozen temporal splits."""
import argparse
import json
from pathlib import Path

from catboost import CatBoostRanker, Pool
import pandas as pd
from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import arrays, as_of, load, np, pl, prepare, sizes, standardized, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.text_gaps import build_train

def rank_predictions(train, valid, categories=()):
    groups, _, target, _, ideal = group_data(train)
    group_ids = np.repeat(np.arange(len(groups)), groups)
    active = np.repeat(ideal > 0, groups)
    x, names = arrays(train)
    vx, _ = arrays(valid)
    features = x[active]
    if categories:
        features = pd.DataFrame(features, columns=names)
        vx = pd.DataFrame(vx, columns=names)
        for column in categories:
            features[column] = train[column].filter(pl.Series(active)).cast(pl.String).fill_null('__missing__').to_list()
            vx[column] = valid[column].cast(pl.String).fill_null('__missing__').to_list()
    pool = Pool(features, label=target[active], group_id=group_ids[active],
                feature_names=names, cat_features=list(categories))
    model = CatBoostRanker(
        loss_function='YetiRank:mode=NDCG;top=10;dcg_type=Base', iterations=160,
        depth=6, learning_rate=.1, thread_count=6, random_seed=42,
        allow_writing_files=False, verbose=False,
    )
    model.fit(pool)
    return standardized(model.predict(vx), sizes(valid))

def measure(valid, scores_by_name):
    _, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    contact = np.maximum.reduceat(labels, starts) == 3
    normalizer = np.where(active, ideal, 1)
    reference = dcg(scores_by_name['numeric']) / normalizer
    rng = np.random.default_rng(42)
    bootstrap = rng.integers(active.sum(), size=(1000, active.sum()), dtype=np.int32)
    result = {}
    for name, scores in scores_by_name.items():
        ndcg = dcg(scores) / normalizer
        result[name] = {
            'ndcg': float(ndcg[active].mean()), 'contact_ndcg': float(ndcg[contact].mean()),
            'delta_ci95': np.quantile((ndcg[active] - reference[active])[bootstrap].mean(axis=1),
                                     [.025, .975]).tolist(),
        }
    return result

def write_scores(base, score, output):
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test score')
    with output.open('xb') as out:
        base.with_columns(pl.Series('score', score)).sort('original_order').select(
            KEYS + ['score']
        ).write_csv(out)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', choices=['category', 'category_location', 'blend_50', 'blend_75'])
    args = parser.parse_args()
    if args.candidate and args.candidate.startswith('blend_'):
        base = pl.read_csv(args.previous).with_row_index('original_order').sort(KEYS)
        rank = pl.read_csv(args.data).sort(KEYS)
        if not base.select(KEYS).equals(rank.select(KEYS)):
            raise ValueError('Test candidate keys differ')
        weight = int(args.candidate.split('_')[1]) / 100
        score = (1 - weight) * base['score'].to_numpy() + weight * rank['score'].to_numpy()
        write_scores(base, score, args.output)
        return
    raw = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw)
    frame = prepare(raw, corpus)
    del raw
    if args.candidate:
        past, train = build_train(frame, int(frame['day'].max()) + 1)
        test = as_of(prepare(load(args.data / 'test.csv.gz'), corpus), past)
        base = pl.read_csv(args.previous).with_row_index('original_order').sort(KEYS)
        if not base.select(KEYS).equals(test.select(KEYS)):
            raise ValueError('Test candidate keys differ')
        categories = {'category': ('category',), 'category_location': ('category', 'location_id')}
        write_scores(base, rank_predictions(train, test, categories[args.candidate]), args.output)
        return
    with args.output.open('x') as out:
        for day, gap in SPLITS:
            past, train = build_train(frame, day - gap)
            valid = as_of(frame.filter(pl.col('day') == day), past)
            cached = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            if not valid.select(KEYS).equals(cached.select(KEYS)):
                raise ValueError('Validation candidate keys differ')
            rank = rank_predictions(train, valid)
            poisson = poisson_predictions(train, valid)
            base = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
            scores = {
                'numeric': rank,
                'category': rank_predictions(train, valid, ('category',)),
                'category_location': rank_predictions(train, valid, ('category', 'location_id')),
                'blend_50': .5 * rank + .5 * base,
                'blend_75': .75 * rank + .25 * base,
            }
            row = dict(day=day, gap=gap, metrics=measure(valid, scores))
            print(json.dumps(row), file=out, flush=True)
            print(json.dumps(row), flush=True)

if __name__ == '__main__':
    main()
