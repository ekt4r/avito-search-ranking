"""Test relative user-history features with the fixed version-08 ranker."""
import argparse
import json
from pathlib import Path

from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import as_of, load, np, pl, prepare
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import catboost_scores, score_metrics
from ranking.text_gaps import build_train

GROUP = 'search_id'
SEEN_FRACTION = 'user_context_seen_fraction'
CANDIDATE = '24_relative_user_history'

def user_history_context(rows):
    known = pl.col('user_history_present').cast(pl.Int8, strict=False) == 1
    item_views = pl.col('user_item_views_7d').cast(pl.Float64, strict=False)
    total_views = pl.col('user_views_7d').cast(pl.Float64, strict=False)
    hours = pl.col('user_item_hours_since_view').cast(pl.Float64, strict=False)
    price_distance = pl.col('price_vs_user_logcat_median_7d').cast(pl.Float64, strict=False).abs()
    seen = (known & (item_views > 0) & item_views.is_finite()).fill_null(False)
    context = rows.with_columns(
        pl.when(seen).then(item_views.log1p()).alias('_seen_log_views'),
        pl.when(seen & hours.is_finite() & (hours >= 0)).then(hours.log1p()).alias('_seen_log_hours'),
        pl.when(known & price_distance.is_finite()).then(price_distance).alias('user_context_abs_price_distance'),
        pl.when(known).then(seen.mean().over(GROUP)).alias(SEEN_FRACTION),
        pl.when(known & total_views.is_finite() & (total_views > 0) & (item_views >= 0)
                & item_views.is_finite())
        .then(item_views / total_views).alias('user_context_item_view_share'),
    )
    views = pl.col('_seen_log_views')
    age = pl.col('_seen_log_hours')
    distance = pl.col('user_context_abs_price_distance')
    return context.with_columns(
        (views.rank('average', descending=True).over(GROUP) / views.count().over(GROUP))
        .alias('user_context_item_views_rank'),
        (age.rank('average').over(GROUP) / age.count().over(GROUP)).alias('user_context_view_recency_rank'),
        (age - age.min().over(GROUP)).alias('user_context_view_recency_gap'),
        (distance.rank('average').over(GROUP) / distance.count().over(GROUP))
        .alias('user_context_abs_price_rank'),
    ).drop('_seen_log_views', '_seen_log_hours')

def relative_history_slice(valid, scores):
    _, starts, _, dcg, ideal = group_data(valid)
    visible = valid[SEEN_FRACTION].fill_null(0).to_numpy() > 0
    selected = (ideal > 0) & np.logical_or.reduceat(visible, starts)
    return {
        'active_queries': int(selected.sum()),
        'ndcg': {name: float((dcg(score)[selected] / ideal[selected]).mean()) if selected.any() else None
                 for name, score in scores.items()},
    }

def evaluate(source, previous, day, gap):
    past, train = build_train(source, day - gap)
    valid = as_of(source.filter(pl.col('day') == day), past)
    cached = pl.read_parquet(previous / f'validation-day-{day}-gap-{gap}.parquet')
    if not valid.select(KEYS).equals(cached.select(KEYS)):
        raise ValueError('Validation candidate keys differ')
    poisson = poisson_predictions(train, valid)
    companion = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
    control = catboost_scores(train, valid)[160]
    enriched_valid = user_history_context(valid)
    rank = catboost_scores(user_history_context(train), enriched_valid)[160]
    scores = {'v08': .75 * control + .25 * companion, CANDIDATE: .75 * rank + .25 * companion}
    metrics, _ = score_metrics(valid, scores, {})
    return dict(day=day, gap=gap, metrics=metrics, seen_history=relative_history_slice(enriched_valid, scores))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', type=int, nargs=2, metavar=('DAY', 'GAP'), action='append')
    args = parser.parse_args()
    splits = [tuple(split) for split in args.split] if args.split else SPLITS
    if any(split not in SPLITS for split in splits):
        parser.error(f'Supported splits: {SPLITS}')
    source = prepare(load(args.data / 'train.csv.gz'))
    with args.output.open('x') as out:
        for day, gap in splits:
            print(f'Evaluating day {day}, gap {gap}', flush=True)
            row = evaluate(source, args.previous, day, gap)
            print(json.dumps(row), file=out, flush=True)
            print(json.dumps(row), flush=True)

if __name__ == '__main__':
    main()
