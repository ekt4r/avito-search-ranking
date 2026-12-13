"""Price context and pairwise loss ablations for the version-08 ensemble."""
import argparse
import json
from pathlib import Path

from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import arrays, as_of, load, np, pl, prepare, sizes, standardized, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import CatBoostRanker, Pool, catboost_scores, score_metrics, selectors
from ranking.text_gaps import build_train

def peer_features(frame):
    group = ['search_id', 'relevance_band']
    relevance = sum(pl.col(c).rank('average').over('search_id') for c in ('pctr', 'bm25'))
    frame = frame.with_columns(
        ((relevance / (2 * pl.len().over('search_id'))).fill_null(-1) * 4)
        .floor().clip(-1, 3).alias('relevance_band'),
        pl.when(pl.col('price') > 0).then(pl.col('log_price')).alias('positive_log_price'),
    )
    price = pl.col('positive_log_price')
    age = pl.col('item_age_days')
    count = price.count().over(group)
    return frame.with_columns(
        (price - price.median().over(group)).alias('peer_log_price_delta'),
        (age - age.median().over(group)).alias('peer_age_delta'),
        ((price.rank('min').over(group) - 1) / count).alias('peer_price_percentile'),
        ((age.rank('average').over(group) - 1) / age.count().over(group)).alias('peer_age_percentile'),
        (price.rank('min').over(group) - 1).alias('peer_cheaper_count'),
        pl.len().over(group).alias('peer_count'),
    ).drop('relevance_band', 'positive_log_price')

def pair_weights(target, pctr, group_sizes, ideal):
    pairs, weights = [], []
    offset = 0
    for size, normalizer in zip(group_sizes, ideal):
        y = target[offset:offset + size]
        ranks = np.argsort(-pctr[offset:offset + size], kind='stable')
        discount = np.zeros(size)
        top = ranks[:10]
        discount[top] = 1 / np.log2(np.arange(2, len(top) + 2))
        better, worse = np.where((y[:, None] > y[None, :]) &
                                 (discount[:, None] != discount[None, :]))
        if len(better):
            pairs.append(np.column_stack((better + offset, worse + offset)))
            weights.append((y[better] - y[worse]) * abs(discount[better] - discount[worse]) / normalizer)
        offset += size
    weight = np.concatenate(weights)
    return np.concatenate(pairs), weight / weight.mean()

def pair_score(train, valid, weighted):
    groups, _, target, _, ideal = group_data(train)
    rows = np.repeat(ideal > 0, groups)
    active_groups = groups[ideal > 0]
    x, names = arrays(train)
    vx, _ = arrays(valid)
    labels = target[rows]
    pair_args = {}
    if weighted:
        pctr = np.nan_to_num(train['pctr'].to_numpy()[rows], nan=-np.inf)
        pairs, weights = pair_weights(labels, pctr, active_groups, ideal[ideal > 0])
        pair_args = dict(pairs=pairs, pairs_weight=weights)
    pool = Pool(x[rows], label=labels, group_id=np.repeat(np.arange(len(active_groups)), active_groups),
                feature_names=names, **pair_args)
    model = CatBoostRanker(loss_function='PairLogit', iterations=160, depth=6,
                           learning_rate=.1, thread_count=6, random_seed=42,
                           allow_writing_files=False, verbose=False)
    model.fit(pool)
    return standardized(model.predict(vx), sizes(valid))

def predict(train, valid, name):
    if name == 'relative':
        return catboost_scores(peer_features(train), peer_features(valid))[160]
    return pair_score(train, valid, weighted=name == 'weighted_pairlogit')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', choices=['relative', 'pairlogit', 'weighted_pairlogit'])
    args = parser.parse_args()
    raw = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw)
    frame = prepare(raw, corpus)
    del raw
    if args.candidate:
        past, train = build_train(frame, int(frame['day'].max()) + 1)
        valid = as_of(prepare(load(args.data / 'test.csv.gz'), corpus), past)
        base = pl.read_csv(args.previous).with_row_index('original_order').sort(KEYS)
        if not base.select(KEYS).equals(valid.select(KEYS)):
            raise ValueError('Test candidate keys differ')
        score = .75 * predict(train, valid, args.candidate) + .25 * base['score'].to_numpy()
        if not np.isfinite(score).all():
            raise ValueError('Non-finite test score')
        with args.output.open('xb') as out:
            base.with_columns(pl.Series('score', score)).sort('original_order').select(KEYS + ['score']).write_csv(out)
        return
    with args.output.open('x') as out:
        for day, gap in SPLITS:
            past, train = build_train(frame, day - gap)
            valid = as_of(frame.filter(pl.col('day') == day), past)
            cached = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            if not valid.select(KEYS).equals(cached.select(KEYS)):
                raise ValueError('Validation candidate keys differ')
            poisson = poisson_predictions(train, valid)
            companion = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
            scores = {'v08': .75 * catboost_scores(train, valid)[160] + .25 * companion}
            for candidate in ('relative', 'pairlogit', 'weighted_pairlogit'):
                print(day, gap, candidate, flush=True)
                scores[candidate] = .75 * predict(train, valid, candidate) + .25 * companion
            metrics, _ = score_metrics(valid, scores, selectors(valid)[1])
            row = dict(day=day, gap=gap, metrics=metrics)
            print(json.dumps(row), file=out, flush=True)
            print({k: round(v['ndcg'], 6) for k, v in metrics.items()}, flush=True)

if __name__ == '__main__':
    main()
