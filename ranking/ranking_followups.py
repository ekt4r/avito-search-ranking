"""Run ranking hypotheses 10–15 on fixed temporal validation splits."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from catboost import CatBoostRanker, Pool
from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import arrays, as_of, load, np, pl, prepare, sizes, standardized, title_corpus, tokenize
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.semantic_rank import semantic_features
from ranking.text_gaps import build_train

RANK_LOSS = 'YetiRank:mode=NDCG;top=10;dcg_type=Base'
SHUFFLE_SEEDS = (13, 29)

def group_index(frame):
    groups = sizes(frame)
    starts = np.r_[0, np.cumsum(groups[:-1])]
    return groups, starts, np.repeat(np.arange(len(groups)), groups)

def catboost_scores(train, valid, objective=RANK_LOSS, iterations=(160,), depth=6, shuffle=None):
    groups, starts, indices = group_index(train)
    target = train['target'].to_numpy()
    if objective == 'PairLogit':
        target = (target == 3).astype(np.int8)
    active = np.repeat(np.maximum.reduceat(target, starts) > 0, groups)
    rows = np.flatnonzero(active)
    if shuffle is not None:
        rng = np.random.default_rng(shuffle)
        rows = rows[np.lexsort((rng.random(len(rows)), indices[rows]))]
    x, names = arrays(train)
    vx, valid_names = arrays(valid)
    if names != valid_names:
        raise ValueError('Training and inference features differ')
    pool = Pool(x[rows], label=target[rows], group_id=indices[rows], feature_names=names)
    model = CatBoostRanker(loss_function=objective, iterations=max(iterations), depth=depth,
                           learning_rate=.1, thread_count=6, random_seed=42,
                           allow_writing_files=False, verbose=False)
    model.fit(pool)
    return {i: standardized(model.predict(vx, ntree_end=i), sizes(valid)) for i in iterations}

@lru_cache(maxsize=180000)
def title_terms(title):
    words = tokenize(title)
    return set(words), set(zip(words, words[1:]))

@lru_cache(maxsize=30000)
def query_terms(query):
    words = tokenize(query)
    return tuple(dict.fromkeys(words)), tuple(dict.fromkeys(zip(words, words[1:])))

def word_matches(raw):
    def matches():
        for query, title in zip(raw['query'], raw['title']):
            query_words, query_pairs = query_terms(query or '')
            title_words, title_pairs = title_terms(title or '')
            terms = [word for word in query_words if word in title_words]
            terms += [' '.join(pair) for pair in query_pairs if pair in title_pairs]
            yield terms[:12]
    return pl.Series('terms', list(matches()), dtype=pl.List(pl.String))

def daily_word_stats(frame):
    return (
        frame.select('day', 'target', 'terms').explode('terms').drop_nulls('terms')
        .group_by('day', 'terms').agg(pl.len().alias('impressions'),
                                    (pl.col('target') > 0).sum().alias('actions'))
    )

def attach_word_history(rows, daily_stats, cutoff):
    stats = daily_stats.filter(pl.col('day') < cutoff).group_by('terms').agg(
        pl.col('impressions').sum(), pl.col('actions').sum()
    ).filter(pl.col('impressions') >= 5).with_columns(
        ((pl.col('actions') + .4) / (pl.col('impressions') + 20)).alias('rate')
    )
    expanded = (
        rows.select('terms').with_row_index('row').explode('terms')
        .join(stats.select('terms', 'rate'), on='terms', how='left')
        .with_columns(pl.col('terms').str.contains(' ', literal=True).alias('pair'))
    )
    aggregate = expanded.group_by('row').agg(
        pl.col('rate').filter(~pl.col('pair')).mean().alias('word_action_mean'),
        pl.col('rate').filter(~pl.col('pair')).max().alias('word_action_max'),
        pl.col('rate').filter(pl.col('pair')).mean().alias('pair_action_mean'),
        pl.col('rate').filter(pl.col('pair')).max().alias('pair_action_max'),
    ).sort('row').drop('row')
    return rows.drop('terms').hstack(aggregate)

def selectors(valid):
    groups, starts, _ = group_index(valid)
    coverage = np.add.reduceat(valid['query_coverage'].to_numpy(), starts) / groups
    pctr = valid['pctr'].to_numpy()
    largest = np.maximum.reduceat(pctr, starts)
    runner = np.maximum.reduceat(np.where(pctr < np.repeat(largest, groups), pctr, -np.inf), starts)
    top_counts = np.add.reduceat(pctr == np.repeat(largest, groups), starts)
    finite_largest = np.where(np.isfinite(largest), largest, 0)
    margin = np.where(top_counts > 1, 0., finite_largest - runner)
    segments = {
        'short': groups <= 20, 'medium': (groups > 20) & (groups <= 50), 'long': groups > 50,
        'weak_overlap': coverage <= .25, 'strong_overlap': coverage > .25,
        'flat_pctr': margin <= .05, 'steep_pctr': margin > .05,
        'rare_query': np.add.reduceat(valid['query_history_count'].fill_null(0).to_numpy(), starts) == 0,
    }
    categories, frequency = np.unique(valid['category'].to_numpy()[starts], return_counts=True)
    for i in np.argsort(frequency)[-8:]:
        segments[f'category_{categories[i]}'] = valid['category'].to_numpy()[starts] == categories[i]
    return groups, segments

def score_metrics(valid, scores, segments, *, reference='v08'):
    groups, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    contact = np.maximum.reduceat(labels, starts) == 3
    normalizer = np.where(active, ideal, 1)
    group_ids = np.repeat(np.arange(len(groups)), groups)
    positions = np.arange(len(labels)) - np.repeat(starts, groups)
    reference_ndcg = dcg(scores[reference]) / normalizer
    rng = np.random.default_rng(42)
    bootstrap = rng.integers(active.sum(), size=(1000, active.sum()), dtype=np.int32)
    result = {}
    details = {}
    for name, score in scores.items():
        values = dcg(score) / normalizer
        order = np.lexsort((-score, group_ids))
        top_contact = np.maximum.reduceat((positions < 10) & (labels[order] == 3), starts)
        result[name] = dict(
            ndcg=float(values[active].mean()), contact_ndcg=float(values[contact].mean()),
            contact_hit10=float(top_contact[contact].mean()),
            ci95=np.quantile((values[active] - reference_ndcg[active])[bootstrap].mean(axis=1), [.025, .975]).tolist(),
        )
        if name in ('v08', 'v06', '10_gate', '15_word_history'):
            details[name] = {
                segment: {'n': int((mask & active).sum()),
                          'ndcg': float(values[mask & active].mean()) if (mask & active).any() else None}
                for segment, mask in segments.items()
            }
    return result, details

def word_frames(raw, numeric):
    terms = raw.select('day', 'target').with_columns(word_matches(raw))
    source = numeric.with_columns(terms['terms'])
    stats = daily_word_stats(terms)
    reference = pl.concat([
        attach_word_history(source.filter(pl.col('day') == day), stats, day)
        for day in sorted(source['day'].unique())
    ]).sort(KEYS)
    return source, stats, reference

def split_scores(numeric, semantic, words_source, words_stats, word_past, cached, day, gap, chosen):
    cutoff = day - gap
    day_filter = pl.col('day') == day
    past, train = build_train(numeric, cutoff)
    valid = as_of(numeric.filter(day_filter), past)
    if not valid.select(KEYS).equals(cached.select(KEYS)):
        raise ValueError('Validation candidate keys differ')
    print(f'Day {day}, gap {gap}: controls and iteration sweep', flush=True)
    rank = catboost_scores(train, valid, iterations=(80, 160, 320))
    poisson = poisson_predictions(train, valid)
    v06 = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
    def blend(score):
        return .75 * score + .25 * v06
    base = blend(rank[160])
    groups, segments = selectors(valid)
    scores = {'v08': base, 'v06': v06, '12_80': blend(rank[80]), '12_320': blend(rank[320])}
    print('10: gated semantic scores', flush=True)
    sem_past, sem_train = build_train(semantic, cutoff)
    sem_valid = as_of(semantic.filter(day_filter), sem_past)
    semantic_vote = blend(catboost_scores(sem_train, sem_valid)[160])
    scores['10_gate'] = np.where(np.repeat(segments['weak_overlap'], groups), semantic_vote, base)
    del sem_past, sem_train, sem_valid
    print('11: training order', flush=True)
    shuffled = [catboost_scores(train, valid, shuffle=seed)[160] for seed in SHUFFLE_SEEDS]
    for seed, vote in zip(SHUFFLE_SEEDS, shuffled):
        scores[f'11_seed_{seed}'] = blend(vote)
    scores['11_average'] = blend(np.mean(shuffled, axis=0))
    print('13: contact ranker', flush=True)
    contact = catboost_scores(train, valid, objective='PairLogit')[160]
    scores['13_contact'] = .9 * base + .1 * contact
    print('15: historical word and bigram rates', flush=True)
    _, word_train = build_train(word_past, cutoff)
    word_valid = as_of(attach_word_history(words_source.filter(day_filter), words_stats, cutoff), past)
    scores['15_word_history'] = blend(catboost_scores(word_train, word_valid)[160])
    metrics, detail = score_metrics(valid, scores, segments)
    if chosen is None:
        candidates = [
            (detail['v06'][key]['ndcg'] - item['ndcg'], key)
            for key, item in detail['v08'].items() if item['n'] >= 250
        ]
        best_delta, best_key = max(candidates, default=(0., ''))
        chosen = best_key if best_delta > 0 else ''
    gate = segments.get(chosen, np.zeros(len(groups), dtype=bool))
    scores['14_segment_fallback'] = np.where(np.repeat(gate, groups), v06, base)
    extra, _ = score_metrics(valid, {'v08': base, '14_segment_fallback': scores['14_segment_fallback']}, segments)
    metrics.update(extra)
    return dict(day=day, gap=gap, chosen_segment=chosen, metrics=metrics, segments=detail)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--semantic-cache', type=Path, required=True)
    args = parser.parse_args()
    raw = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw)
    numeric = prepare(raw, corpus)
    semantic = numeric.hstack(semantic_features(raw, args.semantic_cache, 'cpu'))
    words_source, words_stats, word_past = word_frames(raw, numeric)
    del raw
    chosen = None
    with args.output.open('x') as out:
        for day, gap in SPLITS:
            cached = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            row = split_scores(numeric, semantic, words_source, words_stats, word_past, cached, day, gap, chosen)
            chosen = row['chosen_segment']
            print(json.dumps(row), file=out, flush=True)
            print({k: round(v['ndcg'], 6) for k, v in row['metrics'].items()}, flush=True)

if __name__ == '__main__':
    main()
