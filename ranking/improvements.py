"""Run rolling validation and compare feature sets and contact objectives."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ranking.baseline import arrays, evaluator, featurize, lgb, load, np, pl, sizes, tokenize

PARAMS = dict(
    metric='None', learning_rate=.09, num_leaves=47, min_data_in_leaf=200,
    max_bin=127, feature_fraction=.9, verbosity=-1, num_threads=6,
    force_col_wise=True, seed=42,
)
CATEGORICAL = ['category', 'location_id']

def title_corpus(raw):
    corpus = Counter()
    corpus_size = 0
    for title in raw['title'][::11]:
        corpus.update(set(tokenize(title or '')))
        corpus_size += 1
    return corpus, corpus_size

def extra_text(raw, corpus_data):
    corpus, corpus_size = corpus_data
    result = np.empty((len(raw), 3), dtype=np.float32)
    for i, (query, title) in enumerate(zip(raw['query'], raw['title'])):
        query_words = set(tokenize(query or ''))
        title_words = tokenize(title or '')
        counts = Counter(title_words)
        length_penalty = 1.2 * (.25 + .75 * len(title_words) / 7)
        bm25 = sum(
            np.log1p((corpus_size - corpus[word] + .5) / (corpus[word] + .5))
            * counts[word] * 2.2 / (counts[word] + length_penalty)
            for word in query_words & counts.keys()
        )
        result[i] = bm25, sum(word in counts for word in query_words), sum(
            word not in counts and any(char.isdigit() for char in word) for word in query_words
        )
    return pl.DataFrame(result, schema=['bm25', 'raw_overlap', 'missing_numeric_tokens'])

def add_history(rows, reference, keys, prefix):
    count = prefix + '_count'
    action = prefix + '_action'
    contact = prefix + '_contact'
    grouped = reference.group_by(keys).agg(
        pl.len().alias(count),
        (pl.col('target') > 0).sum().alias(action),
        (pl.col('target') == 3).sum().alias(contact),
    )
    rows = rows.join(grouped, on=keys, how='left', maintain_order='left')
    if prefix == 'item_train':
        return rows.rename({
            count: 'item_train_impressions',
            action: 'item_train_actions',
            contact: 'item_train_contacts',
        })
    return rows.with_columns(
        ((pl.col(action) + .25) / (pl.col(count) + 10)).alias(prefix + '_action_rate'),
        ((pl.col(contact) + .005) / (pl.col(count) + 10)).alias(prefix + '_contact_rate'),
    ).drop(action, contact)

def prepare(raw, corpus_data=None):
    if corpus_data is None:
        corpus_data = title_corpus(raw)
    return featurize(raw).hstack(extra_text(raw, corpus_data)).with_columns(raw['query'])

def as_of(rows, history, smooth=True):
    rows = add_history(rows, history, 'item_id', 'item_train')
    if smooth:
        rows = rows.with_columns(
            ((pl.col('item_train_actions') + .25) / (pl.col('item_train_impressions') + 10)).alias('item_action_rate'),
            ((pl.col('item_train_contacts') + .005) / (pl.col('item_train_impressions') + 10)).alias('item_contact_rate'),
        )
        rows = add_history(rows, history, ['query', 'item_id'], 'query_item')
        rows = add_history(rows, history, 'query', 'query_history')
    return rows.drop('query')

def standardized(score, groups):
    starts = np.r_[0, np.cumsum(groups)[:-1]]
    centered = score - np.repeat(np.add.reduceat(score, starts) / groups, groups)
    scale = np.sqrt(np.add.reduceat(centered ** 2, starts) / groups).clip(1e-8)
    return centered / np.repeat(scale, groups)

def fit_predict(train, valid, objective, rounds, mask=None, target=None):
    x, names = arrays(train)
    vx, _ = arrays(valid)
    y = train['target'].to_numpy() if target is None else target
    groups = sizes(train) if objective == 'lambdarank' else None
    if mask is not None:
        x, y = x[mask], y[mask]
    params = dict(PARAMS, objective=objective)
    if objective == 'lambdarank':
        params.update(learning_rate=.075, label_gain=[0, 1, 2, 3], lambdarank_truncation_level=13)
    if mask is not None:
        params.update(min_data_in_leaf=80, num_leaves=23)
    data = lgb.Dataset(x, label=y, group=groups, feature_name=names, categorical_feature=CATEGORICAL)
    model = lgb.train(params, data, num_boost_round=rounds)
    return model.predict(vx, raw_score=objective == 'poisson')

def baseline_columns(frame):
    remove = ['bm25', 'raw_overlap', 'missing_numeric_tokens', 'item_action_rate',
              'item_contact_rate'] + [name for name in frame.columns if name.startswith(('query_item_', 'query_history_'))]
    return frame.drop(remove)

def evaluate(frame, days, day, gap):
    cutoff = day - gap
    historical = frame.filter(pl.col('day') < cutoff)
    train = pl.concat([
        as_of(historical.filter(pl.col('day') == d), historical.filter(pl.col('day') < d))
        for d in days if d < cutoff
    ])
    valid = as_of(frame.filter(pl.col('day') == day), historical)
    valid_groups = sizes(valid)
    target = valid['target'].to_numpy()
    metric = evaluator(target, valid_groups)
    contact_group = np.repeat(np.add.reduceat(target == 3, np.r_[0, np.cumsum(valid_groups)[:-1]]) > 0, valid_groups)
    contact_metric = evaluator(target[contact_group], valid_groups[np.add.reduceat(
        target == 3, np.r_[0, np.cumsum(valid_groups)[:-1]]) > 0])
    rank = standardized(fit_predict(baseline_columns(train), baseline_columns(valid), 'lambdarank', 11), valid_groups)
    poisson = standardized(fit_predict(baseline_columns(train), baseline_columns(valid), 'poisson', 68), valid_groups)
    enhanced = standardized(fit_predict(train, valid, 'poisson', 68), valid_groups)
    text_only = standardized(fit_predict(
        train.drop([c for c in train.columns if c.startswith(('item_action_rate', 'item_contact_rate', 'query_item_', 'query_history_'))]),
        valid.drop([c for c in valid.columns if c.startswith(('item_action_rate', 'item_contact_rate', 'query_item_', 'query_history_'))]),
        'poisson', 68), valid_groups)
    y = train['target'].to_numpy()
    active = fit_predict(train, valid, 'binary', 68, target=y > 0)
    conditional_contact = fit_predict(train, valid, 'binary', 45, mask=y > 0, target=y == 3)
    hurdle = standardized(np.log(active.clip(1e-12)) + np.log1p(2 * conditional_contact), valid_groups)
    baseline = .2 * rank + .8 * poisson
    blended = .2 * rank + .6 * enhanced + .2 * hurdle
    variants = dict(pctr=valid['pctr'].to_numpy(), baseline=baseline, text=.2 * rank + .8 * text_only,
                    extended=.2 * rank + .8 * enhanced, separate_contact=.2 * rank + .8 * hurdle,
                    blend=blended)
    return {
        'day': day, 'gap': gap, 'contacts': int((target == 3).sum()),
        'item_coverage': float(valid['item_train_impressions'].is_not_null().mean()),
        'query_item_coverage': float(valid['query_item_count'].is_not_null().mean()),
        'metrics': {name: {'ndcg': metric(score), 'contact_ndcg': contact_metric(score[contact_group])}
                    for name, score in variants.items()},
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    raw = load(args.train)
    frame = prepare(raw)
    days = sorted(frame['day'].unique())
    for day, gap in [(2, 0), (3, 0), (4, 0), (4, 3)]:
        result = evaluate(frame, days, day, gap)
        print(json.dumps(result), flush=True)
        with args.results.open('a') as output:
            output.write(json.dumps(result) + '\n')

if __name__ == '__main__':
    main()
