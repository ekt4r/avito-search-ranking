import os
os.environ.setdefault('POLARS_MAX_THREADS', '6')
import re
from functools import lru_cache

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

KEYS = ['search_id', 'item_id']
TEXT = ['query', 'title']
TOKEN = re.compile(r'[^\W_]+')
DISCOUNT = 1 / np.log2(np.arange(2, 12))

@lru_cache(maxsize=180000)
def tokenize(text):
    return tuple(TOKEN.findall(text.lower().replace('ё', 'е')))

@lru_cache(maxsize=30000)
def query_parts(query):
    words = tokenize(query)
    normalized = ' '.join(words)
    return (
        frozenset(words),
        frozenset(w[:4] for w in words),
        frozenset(w for w in words if any(c.isdigit() for c in w)),
        normalized,
        frozenset(normalized[i:i + 3] for i in range(len(normalized) - 2)),
    )

def text_features(queries, titles):
    features = np.empty((len(queries), 10), dtype=np.float32)
    for i, (query, title) in enumerate(zip(queries, titles)):
        words, stems, numbers, normalized, trigrams = query_parts(query or '')
        title_words = tokenize(title or '')
        title_phrase = ' '.join(title_words)
        title_set = set(title_words)
        matches = len(words & title_set)
        stem_matches = len(stems & {word[:4] for word in title_words})
        char_matches = len(trigrams & {title_phrase[j:j + 3] for j in range(len(title_phrase) - 2)})
        features[i] = (
            len(words), len(title_words), matches, matches / max(len(words), 1),
            matches / max(len(title_set), 1), stem_matches / max(len(stems), 1),
            len(numbers & title_set) / max(len(numbers), 1), len(numbers),
            bool(normalized and normalized in title_phrase), char_matches / max(len(trigrams), 1),
        )
    return pl.DataFrame(features, schema=[
        'query_words', 'title_words', 'exact_matches', 'query_coverage', 'title_coverage',
        'prefix_coverage', 'number_coverage', 'query_numbers', 'phrase_match', 'trigram_coverage',
    ])

def load(path):
    frame = pl.read_csv(path, infer_schema_length=10000, schema_overrides={
        'search_id': pl.String, 'item_id': pl.String, 'query': pl.String, 'title': pl.String,
        'price': pl.Float32, 'item_age_days': pl.Float32, 'pctr': pl.Float32,
        'category': pl.Int32, 'location_id': pl.Int32, 'day': pl.Int8,
    }).sort(KEYS)
    print(path, frame.shape, flush=True)
    return frame

def featurize(frame):
    result = frame.drop('title').hstack(text_features(frame['query'], frame['title']))
    result = result.with_columns(
        pl.col('price').clip(0, None).log1p().alias('log_price'),
        pl.len().over('search_id').alias('search_size'),
        pl.len().over(['search_id', 'location_id']).alias('location_in_search'),
        pl.len().over(['day', 'item_id']).alias('item_daily_frequency'),
        pl.len().over(['day', 'query']).alias('query_daily_rows'),
    )
    columns = ['pctr', 'log_price', 'item_age_days', 'prefix_coverage', 'trigram_coverage']
    return result.with_columns(
        *[(pl.col(col) - pl.col(col).mean().over('search_id')).alias(col + '_centered') for col in columns],
        *[(pl.col(col).rank('average', descending=True).over('search_id') / pl.col('search_size')).alias(col + '_rank') for col in columns],
        (pl.col('pctr') / pl.col('pctr').max().over('search_id').clip(1e-8, None)).alias('pctr_vs_max'),
    ).drop('query')

def history(rows, reference):
    stats = reference.group_by('item_id').agg(
        pl.len().alias('item_train_impressions'),
        (pl.col('target') > 0).sum().alias('item_train_actions'),
        (pl.col('target') == 3).sum().alias('item_train_contacts'),
    )
    return rows.join(stats, on='item_id', how='left', maintain_order='left')

def historical_train(frame):
    return pl.concat([
        history(frame.filter(pl.col('day') == day), frame.filter(pl.col('day') < day))
        for day in sorted(frame['day'].unique())
    ])

def arrays(frame):
    names = [name for name in frame.columns if name not in KEYS + ['day', 'target']]
    return np.ascontiguousarray(frame.select(pl.col(names).cast(pl.Float32)).to_numpy()), names

def sizes(frame):
    search = frame['search_id'].to_numpy()
    return np.diff(np.r_[0, np.flatnonzero(search[1:] != search[:-1]) + 1, len(search)])

def evaluator(target, group_sizes):
    groups = np.repeat(np.arange(len(group_sizes)), group_sizes)
    starts = np.r_[0, np.cumsum(group_sizes)[:-1]]
    position = np.arange(len(target)) - np.repeat(starts, group_sizes)
    top = position < 10
    weights = DISCOUNT[position[top]]
    def dcg(score):
        order = np.lexsort((-score, groups))
        return np.bincount(groups[top], weights=target[order[top]] * weights, minlength=len(group_sizes))
    ideal = dcg(target)
    positive = ideal > 0
    def metric(score):
        return np.mean(dcg(score)[positive] / ideal[positive])
    return metric

def main():
    raw = load('train.csv.gz')
    print(raw.group_by('target').len().sort('target'), flush=True)
    train = historical_train(featurize(raw))
    del raw
    valid = train.filter(pl.col('day') == train['day'].max())
    fit = train.filter(pl.col('day') < train['day'].max())
    x, names = arrays(fit)
    vx, _ = arrays(valid)
    y = fit['target'].to_numpy()
    vy = valid['target'].to_numpy()
    vg = sizes(valid)
    metric = evaluator(vy, vg)
    print('baseline', metric(valid['pctr'].to_numpy()), flush=True)
    params = dict(
        objective='lambdarank', metric='ndcg', eval_at=[10], label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=13, learning_rate=.075, num_leaves=47,
        min_data_in_leaf=200, feature_fraction=.9, max_bin=127,
        verbosity=-1, num_threads=6, force_col_wise=True, seed=42,
    )
    categorical = ['category', 'location_id']
    datasets = [
        lgb.Dataset(x, label=y, group=sizes(fit), feature_name=names, categorical_feature=categorical),
        lgb.Dataset(vx, label=vy, group=vg, feature_name=names, categorical_feature=categorical),
    ]
    def exact_metric(predictions, _dataset):
        return 'active_ndcg10', metric(predictions), True

    params['metric'] = 'None'
    ranker = lgb.train(params, datasets[0], num_boost_round=160, valid_sets=[datasets[1]],
                       feval=exact_metric, callbacks=[lgb.log_evaluation(20), lgb.early_stopping(18)])
    rank_scores = ranker.predict(vx)
    point_params = dict(params, objective='poisson', learning_rate=.09, num_leaves=47)
    point = lgb.train(
        point_params,
        lgb.Dataset(x, label=y, feature_name=names, categorical_feature=categorical),
        num_boost_round=160,
        valid_sets=[lgb.Dataset(vx, label=vy, feature_name=names, categorical_feature=categorical)],
        feval=exact_metric, callbacks=[lgb.log_evaluation(20), lgb.early_stopping(20)],
    )
    point_scores = np.log(point.predict(vx))

    def standardize(scores, groups):
        starts = np.r_[0, np.cumsum(groups)[:-1]]
        centered = scores - np.repeat(np.add.reduceat(scores, starts) / groups, groups)
        variance = np.add.reduceat(centered ** 2, starts) / groups
        return centered / np.repeat(np.sqrt(variance).clip(1e-8), groups)

    rank_scores = standardize(rank_scores, vg)
    point_scores = standardize(point_scores, vg)
    results = [(metric((1 - w) * rank_scores + w * point_scores), w)
               for w in [0, .2, .4, .6, .8, 1]]
    print('validation blends (ndcg, pointwise share)', results, flush=True)
    best, weight = max(results)
    if best <= 0.2791072470924694:
        print('keeping previous submission', flush=True)
        return
    del datasets, x, vx, fit, valid
    test = history(featurize(load('test.csv.gz')), train)
    tx, _ = arrays(test)
    x, _ = arrays(train)
    target = train['target'].to_numpy()
    scores = np.zeros(len(test))
    if weight < 1:
        full_ranker = lgb.Dataset(x, label=target, group=sizes(train),
                                  feature_name=names, categorical_feature=categorical)
        model = lgb.train(params, full_ranker, num_boost_round=ranker.best_iteration)
        scores += (1 - weight) * standardize(model.predict(tx), sizes(test))
        del full_ranker
    if weight > 0:
        full_point = lgb.Dataset(x, label=target, feature_name=names, categorical_feature=categorical)
        model = lgb.train(point_params, full_point, num_boost_round=point.best_iteration)
        scores += weight * standardize(np.log(model.predict(tx)), sizes(test))
    sample = pl.read_csv('sample_submission.csv', schema_overrides={'search_id': pl.String, 'item_id': pl.String})
    predictions = test.select(KEYS).with_columns(pl.Series('score', scores))
    output = sample.select(KEYS).join(predictions, on=KEYS, how='left', validate='1:1', maintain_order='left')
    assert len(output) == len(test) and output['score'].is_finite().fill_null(False).all()
    output.write_csv('submission-baseline-reproduced.csv')
    print('verified submission rows', len(output), flush=True)

if __name__ == '__main__':
    main()
