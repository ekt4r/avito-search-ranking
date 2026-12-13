"""Temporal history and lexical feature blocks for experiments 20–23."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import as_of, load, np, pl, prepare, title_corpus, tokenize
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import catboost_scores, daily_word_stats, attach_word_history, word_matches
from ranking.text_gaps import build_train

ATTR = re.compile(r'(?<!\d)(\d+(?:[.,]\d+)?)\s*(гб|gb|тб|tb|мб|mb|мм|mm|см|cm|дюйм\w*|["″])')
SIZE = re.compile(r'(?<![а-яa-z0-9])[rр]\s*(\d{2})(?!\d)')

@lru_cache(maxsize=180000)
def text_parts(text):
    attrs = {}
    for value, unit in ATTR.findall(text.lower()):
        unit = {'gb':'гб','tb':'тб','mb':'мб','mm':'мм','cm':'см'}.get(unit, unit)
        if unit.startswith('дюйм') or unit in ('"', '″'):
            unit = 'inch'
        elif unit in ('гб', 'тб', 'мб'):
            value = str(float(value.replace(',', '.')) * {'гб':1.,'тб':1024.,'мб':1/1024}[unit])
            unit = 'storage'
        attrs.setdefault(unit, set()).add(value.replace(',', '.'))
    for size in SIZE.findall(text.lower()):
        attrs.setdefault('rim', set()).add(size)
    return frozenset(tokenize(text)), attrs

def lexical(raw, corpus):
    frequencies, _ = corpus
    features = np.empty((len(raw), 4), dtype=np.float32)
    for i, (q, t) in enumerate(zip(raw['query'], raw['title'])):
        qw, qa = text_parts(q or '')
        tw, ta = text_parts(t or '')
        rare = min(qw, key=lambda w: (frequencies[w], w)) if qw else ''
        common = qa.keys() & ta.keys()
        conflict = sum(not qa[k] & ta[k] for k in common)
        weighted = [1 / np.log2(2 + frequencies[w]) for w in qw & tw]
        features[i] = rare in tw, max(weighted, default=0), conflict, len(common)
    return pl.DataFrame(features, schema=['lex_rare_match','lex_matched_rarity','lex_conflicts','lex_compared_attributes'])

def source_frame(raw, corpus, lex_corpus):
    frame = prepare(raw, corpus).hstack(lexical(raw, lex_corpus))
    norm = (raw['query'].fill_null('').str.to_lowercase().str.replace_all('ё','е')
            .str.replace_all(r'[^\p{L}\p{N}]+', ' ').str.strip_chars()).rename('normalized_query')
    return frame.with_columns(norm, word_matches(raw))

def stats_join(rows, past, keys, prefix):
    hist = past.group_by(keys).agg(
        pl.len().alias(prefix+'n'),
        (pl.col('target') == 1).sum().alias(prefix+'open'),
        (pl.col('target') == 3).sum().alias(prefix+'contact'),
        pl.col('day').filter(pl.col('target') > 0).max().alias(prefix+'last'),
    )
    return rows.join(hist, on=keys, how='left', maintain_order='left')

def pair_history(rows, past):
    for keys, prefix in [(['normalized_query','item_id'],'norm_'), (['item_id'],'item_')]:
        relevant = past.filter(pl.col('normalized_query') != '') if len(keys) == 2 else past
        rows = stats_join(rows, relevant, keys, prefix)
    return rows.with_columns(
        pl.col('norm_n').alias('hist_norm_count'),
        pl.col('item_n').alias('hist_item_count'),
        ((pl.col('norm_open') + 10 * (pl.col('item_open') + .2) / (pl.col('item_n') + 10))
         / (pl.col('norm_n') + 10)).fill_null((pl.col('item_open') + .2) / (pl.col('item_n') + 10))
         .alias('hist_open_rate'),
        ((pl.col('norm_contact') + 15 * (pl.col('item_contact') + .01) / (pl.col('item_n') + 15))
         / (pl.col('norm_n') + 15)).fill_null((pl.col('item_contact') + .01) / (pl.col('item_n') + 15))
         .alias('hist_contact_rate'),
        (pl.col('day').cast(pl.Int32) - pl.coalesce('norm_last','item_last').cast(pl.Int32)).alias('rec_last_action'),
        (pl.col('day').cast(pl.Int32) - pl.col('item_last').cast(pl.Int32)).alias('rec_last_item_action'),
    ).drop(*(prefix+suffix for prefix in ('norm_','item_') for suffix in ('n','open','contact','last')))

def historical_price(rows, past):
    positive = past.filter(pl.col('price') > 0)
    for key, prefix in [('normalized_query','query_'),('category','cat_')]:
        ref = positive.filter(pl.col(key) != '') if key == 'normalized_query' else positive
        stats = ref.group_by(key).agg(pl.col('search_id').n_unique().alias(prefix+'searches'),
            pl.col('log_price').median().alias(prefix+'median'),
            pl.col('log_price').quantile(.25).alias(prefix+'q25'),
            pl.col('log_price').quantile(.75).alias(prefix+'q75'))
        rows = rows.join(stats, on=key, how='left', maintain_order='left')
    query_ok = pl.col('query_searches') >= 5
    def select(suffix):
        return pl.when(query_ok).then(pl.col('query_'+suffix)).otherwise(pl.col('cat_'+suffix))
    price = pl.when(pl.col('price') > 0).then(pl.col('log_price'))
    return rows.with_columns(
        (price - select('median')).alias('price_history_delta'),
        (select('q75') - select('q25')).alias('price_history_iqr'),
        (price - select('median')).truediv((select('q75') - select('q25')).clip(.1)).alias('price_history_scaled'),
        pl.col('query_searches').alias('price_history_query_searches'),
        (price - pl.col('cat_median')).alias('price_history_category_delta'),
    ).drop(*(prefix+suffix for prefix in ('query_','cat_') for suffix in ('searches','median','q25','q75')))

def word_recency(rows, daily, cutoff):
    prior = daily.filter(pl.col('day') < cutoff)
    latest = prior['day'].max()
    stats = prior.group_by('terms').agg(pl.col('impressions').sum().alias('total'),
        pl.col('day').max().alias('last_day'))
    if latest is not None:
        recent = prior.filter(pl.col('day') == latest).select(
            'terms', pl.col('impressions').alias('recent_n'),
            ((pl.col('actions') + .4) / (pl.col('impressions') + 20)).alias('recent_rate'))
        stats = stats.join(recent, on='terms', how='left')
    else:
        stats = stats.with_columns(pl.lit(None, dtype=pl.Float64).alias('recent_rate'),
                                   pl.lit(None, dtype=pl.UInt32).alias('recent_n'))
    expanded = rows.select('day','terms').with_row_index('row').explode('terms').join(
        stats, on='terms', how='left'
    ).with_columns(
        pl.col('terms').str.contains(' ', literal=True).alias('pair'),
        (pl.col('day').cast(pl.Int32) - pl.col('last_day').cast(pl.Int32)).alias('lag'))
    aggs = []
    for kind, mask in [('word', ~pl.col('pair')), ('pair', pl.col('pair'))]:
        for col, method in [('recent_rate','mean'),('recent_rate','max'),('recent_n','max'),('total','max'),('lag','min')]:
            aggs.append(getattr(pl.col(col).filter(mask),method)().alias(f'fresh_{kind}_{col}_{method}'))
    return rows.hstack(expanded.group_by('row').agg(aggs).sort('row').drop('row'))

def enrich(rows, past, daily, cutoff):
    rows = word_recency(rows, daily, cutoff)
    rows = attach_word_history(rows, daily, cutoff)
    rows = pair_history(rows, past)
    rows = historical_price(rows, past)
    return as_of(rows.drop('normalized_query'), past)

def select_features(frame, variant):
    common = ('word_action_', 'pair_action_')
    enabled = {
        'v08': (), 'v15_features': common, '20_history': ('hist_',),
        '20_recency': ('hist_','rec_'), '21_price': ('price_history_',),
        '22_words_recent': common + ('fresh_',), '23_lexical': ('lex_',),
        'all_features': ('hist_', 'rec_', 'price_history_', 'fresh_', 'lex_') + common,
    }
    added = enabled['all_features']
    return frame.drop([c for c in frame.columns if c.startswith(added) and not c.startswith(enabled[variant])])

NAMES = ['v08', 'v15_features', '20_history', '20_recency', '21_price', '22_words_recent', '23_lexical', 'all_features']

def metrics(valid, scores):
    groups, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    contact = np.maximum.reduceat(labels, starts) == 3
    new_pair = valid['hist_norm_count'].is_not_null().to_numpy() & valid['query_item_count'].is_null().to_numpy()
    segments = {'ndcg':active, 'contact_ndcg':contact,
                'new_pair_ndcg':active & np.maximum.reduceat(new_pair, starts)}
    reference = dcg(scores['v08']) / np.where(active, ideal, 1)
    rng = np.random.default_rng(42)
    boot = rng.integers(active.sum(), size=(1000, active.sum()), dtype=np.int32)
    result = {}
    for name, score in scores.items():
        values = dcg(score) / np.where(active, ideal, 1)
        result[name] = {k:float(values[m].mean()) if m.any() else None for k,m in segments.items()}
        result[name]['ci95'] = np.quantile((values[active]-reference[active])[boot].mean(axis=1),[.025,.975]).tolist()
    coverage = dict(exact=float(valid['query_item_count'].is_not_null().mean()),
                    normalized=float(valid['hist_norm_count'].is_not_null().mean()),
                    item=float(valid['hist_item_count'].is_not_null().mean()),
                    extra_covered_rows=int(new_pair.sum()), new_pair_queries=int(segments['new_pair_ndcg'].sum()))
    return result, coverage

def export(train, valid, args):
    base = pl.read_csv(args.previous).with_row_index('original_order').sort(KEYS)
    if not base.select(KEYS).equals(valid.select(KEYS)):
        raise ValueError('Test candidate keys differ')
    rank = catboost_scores(train, valid)[160]
    score = .75 * rank + .25 * base['score'].to_numpy()
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test score')
    with args.output.open('xb') as out:
        base.with_columns(pl.Series('score',score)).sort('original_order').select(KEYS+['score']).write_csv(out)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', choices=NAMES)
    args = parser.parse_args()
    raw = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw)
    lex_corpus = title_corpus(raw.filter(pl.col('day') == raw['day'].min()))
    if args.candidate == '23_lexical':
        source = prepare(raw, corpus).hstack(lexical(raw, lex_corpus))
        del raw
        _, train = build_train(source, int(source['day'].max()) + 1)
        test = load(args.data / 'test.csv.gz')
        valid = as_of(prepare(test, corpus).hstack(lexical(test, lex_corpus)), source)
        export(train, valid, args)
        return
    source = source_frame(raw, corpus, lex_corpus)
    del raw
    daily = daily_word_stats(source)
    days = sorted(source['day'].unique())
    training = {
        day: enrich(source.filter(pl.col('day') == day),source.filter(pl.col('day') < day),daily,day)
        for day in days
    }
    if args.candidate:
        cutoff = max(days)+1
        test = source_frame(load(args.data/'test.csv.gz'),corpus,lex_corpus)
        valid = enrich(test,source,daily,cutoff)
        train = pl.concat(list(training.values()))
        export(select_features(train,args.candidate), select_features(valid,args.candidate), args)
        return
    with args.output.open('x') as out:
        for day,gap in SPLITS:
            cutoff = day-gap
            past = source.filter(pl.col('day') < cutoff)
            train = pl.concat([training[d] for d in days if d < cutoff])
            valid = training[day] if not gap else enrich(source.filter(pl.col('day') == day),past,daily,cutoff)
            cached = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            if not valid.select(KEYS).equals(cached.select(KEYS)):
                raise ValueError('Validation candidate keys differ')
            baseline_train,baseline_valid = [select_features(f,'v08') for f in (train,valid)]
            poisson = poisson_predictions(baseline_train,baseline_valid)
            companion = dict(variants(cached))['sqrt-0.1'] + .54*(poisson['idcg']-poisson['all'])
            scores = {}
            for name in NAMES:
                print(day,gap,name,flush=True)
                rank = catboost_scores(select_features(train,name),select_features(valid,name))[160]
                scores[name] = .75*rank + .25*companion
            values,coverage = metrics(valid,scores)
            print(json.dumps(dict(day=day,gap=gap,metrics=values,coverage=coverage)),file=out,flush=True)
            print({k:round(v['ndcg'],6) for k,v in values.items()},coverage,flush=True)

if __name__ == '__main__':
    main()
