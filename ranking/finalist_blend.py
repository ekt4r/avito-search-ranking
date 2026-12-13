"""Evaluate the fixed 50:50 blend of experiments 11 and 20b."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl

from ranking.history_features import enrich, select_features, source_frame
from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import load, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import SHUFFLE_SEEDS, catboost_scores, daily_word_stats, score_metrics

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'
LABELS = KEYS + ['target']
CONTROL = '15_word_history'
RECENCY = '20_recency'
SHUFFLED = '11_average'
CANDIDATE = '25_blend'
CONTROLS = {
    '10-15-followups': ('v08', SHUFFLED, CONTROL),
    '20-23-features': (RECENCY,),
}


def read_controls(versions_by_folder=CONTROLS):
    controls = {split: {} for split in SPLITS}
    for folder, versions in versions_by_folder.items():
        with (EXPERIMENTS / folder / 'metrics.jsonl').open() as records:
            for line in records:
                row = json.loads(line)
                split = (row['day'], row['gap'])
                for version in versions:
                    controls[split][version] = row['metrics'][version]['ndcg']
    return controls


def prepare_days(data):
    raw = load(data / 'train.csv.gz')
    corpus = title_corpus(raw)
    lex_corpus = title_corpus(raw.filter(pl.col('day') == raw['day'].min()))
    source = source_frame(raw, corpus, lex_corpus)
    del raw
    daily = daily_word_stats(source)
    day_frames = {}
    for day in sorted(source['day'].unique()):
        print(f'Preparing features for day {day}', flush=True)
        day_frames[day] = enrich(
            source.filter(pl.col('day') == day), source.filter(pl.col('day') < day), daily, day
        )
    return source, daily, day_frames


def require_alignment(rows, reference):
    if not rows.select(LABELS).equals(reference.select(LABELS)):
        raise ValueError('Validation candidate keys or labels differ')
    if rows.select(pl.struct(KEYS).n_unique()).item() != rows.height:
        raise ValueError('Validation candidate keys repeat')
    if not rows.select(KEYS).equals(rows.select(KEYS).sort(KEYS)):
        raise ValueError('Validation candidate keys must be in lexicographic order')


def predict_split(source, daily, day_frames, cached, day, gap):
    cutoff = day - gap
    train = pl.concat([frame for d, frame in day_frames.items() if d < cutoff])
    valid = day_frames[day]
    if gap:
        valid = enrich(
            source.filter(pl.col('day') == day), source.filter(pl.col('day') < cutoff), daily, cutoff
        )
    require_alignment(valid, cached)

    base_train = select_features(train, 'v08')
    base_valid = select_features(valid, 'v08')
    print('  Shared Poisson branch (06)', flush=True)
    poisson = poisson_predictions(base_train, base_valid)
    companion = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])

    print('  CatBoost control (08)', flush=True)
    rank = catboost_scores(base_train, base_valid)[160]
    scores = {'v08': .75 * rank + .25 * companion}
    shuffled = []
    for seed in SHUFFLE_SEEDS:
        print(f'  CatBoost row shuffle (11), seed {seed}', flush=True)
        shuffled.append(catboost_scores(base_train, base_valid, shuffle=seed)[160])
    scores[SHUFFLED] = .75 * np.mean(shuffled, axis=0) + .25 * companion
    for version, features in ((CONTROL, 'v15_features'), (RECENCY, '20_recency')):
        print(f'  CatBoost {version}', flush=True)
        rank = catboost_scores(select_features(train, features), select_features(valid, features))[160]
        scores[version] = .75 * rank + .25 * companion
    scores[CANDIDATE] = .5 * scores[SHUFFLED] + .5 * scores[RECENCY]
    return valid.select(LABELS).with_columns(pl.Series(name, score) for name, score in scores.items())


def evaluate(predictions, expected, day, gap, *, candidate=CANDIDATE, parents=(SHUFFLED, RECENCY)):
    scores = {name: predictions[name].to_numpy() for name in (*expected, candidate)}
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError('Non-finite validation scores')
    if parents is not None:
        first, second = parents
        if not np.array_equal(scores[candidate], .5 * scores[first] + .5 * scores[second]):
            raise ValueError('Saved predictions do not match the fixed 50:50 blend')
    metrics, _ = score_metrics(predictions, scores, {}, reference=CONTROL)
    for name, ndcg in expected.items():
        actual = metrics[name]['ndcg']
        if not math.isclose(actual, ndcg, abs_tol=1e-8, rel_tol=0):
            raise ValueError(f'Day {day}, gap {gap}, {name}: NDCG {actual:.12f}, expected {ndcg:.12f}')
    _, _, _, dcg, ideal = group_data(predictions)
    active = ideal > 0
    delta = (dcg(scores[candidate])[active] - dcg(scores[CONTROL])[active]) / ideal[active]
    return dict(day=day, gap=gap, metrics=metrics), delta


def summarize(records, deltas, *, candidate=CANDIDATE):
    regular = [record['metrics'] for record in records if record['gap'] == 0]
    gap_metrics = next(record['metrics'] for record in records if record['gap'] == 3)
    means = {
        version: {
            metric: float(np.mean([day[version][metric] for day in regular]))
            for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')
        }
        for version in regular[0]
    }
    rng = np.random.default_rng(42)
    bootstrap = np.zeros(1000)
    for (day, gap), delta in deltas.items():
        if gap == 0:
            draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
            bootstrap += delta[draws].mean(axis=1) / len(regular)
    ci = np.quantile(bootstrap, [.025, .975]).tolist()
    criteria = {
        'ndcg_above_v15': means[candidate]['ndcg'] > means[CONTROL]['ndcg'],
        'contact_ndcg_at_least_v20b': means[candidate]['contact_ndcg'] >= means[RECENCY]['contact_ndcg'],
        'gap_ndcg_at_least_v20b': gap_metrics[candidate]['ndcg'] >= gap_metrics[RECENCY]['ndcg'],
    }
    return dict(
        mean_days_2_4=means, gap_day_4=gap_metrics, delta_ci95_vs_v15=ci,
        criteria=criteria, accepted=all(criteria.values()),
    )


def export_predictions(data, output, parent_files=(
    EXPERIMENTS / '10-15-followups' / 'submission-shuffle-average.csv',
    EXPERIMENTS / '20-23-features' / 'submission-history-recency.csv',
)):
    schema = {key: pl.String for key in KEYS}
    sample = pl.read_csv(data / 'sample_submission.csv', schema_overrides=schema).select(KEYS)
    order = sample.with_row_index('original_order').sort(KEYS)
    parents = [pl.read_csv(path, schema_overrides=schema).sort(KEYS) for path in parent_files]
    if sample.n_unique() != sample.height or any(
        not parent.select(KEYS).equals(order.select(KEYS)) for parent in parents
    ):
        raise ValueError('Test candidate keys differ or repeat')
    scores = [parent['score'].to_numpy() for parent in parents]
    if not all(np.isfinite(score).all() for score in scores):
        raise ValueError('Non-finite test scores in a parent submission')
    blend = order.with_columns(pl.Series('score', .5 * scores[0] + .5 * scores[1]))
    write_packed_predictions(data, output, blend.sort('original_order').select(KEYS + ['score']))


def write_packed_predictions(data, output, predictions):
    csv_path = output / 'submission-blend.csv'
    tmp_csv = csv_path.with_suffix('.csv.tmp')
    predictions.write_csv(tmp_csv)
    txt_path = output / 'submission-blend-top10.txt'
    tmp_txt = txt_path.with_suffix('.txt.tmp')
    tmp_txt.unlink(missing_ok=True)
    subprocess.run(
        [sys.executable, str(data / 'pack_submission.py'), str(tmp_csv),
         '--candidates', str(data / 'test.csv.gz'), '--output', str(tmp_txt)],
        check=True,
    )
    tmp_csv.replace(csv_path)
    tmp_txt.replace(txt_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    controls = read_controls()
    prepared = None
    records, deltas = [], {}
    for day, gap in SPLITS:
        print(f'Evaluating day {day}, gap {gap}', flush=True)
        name = f'validation-day-{day}-gap-{gap}.parquet'
        checkpoint = args.output / name
        cached = pl.read_parquet(args.previous / name)
        if checkpoint.exists():
            predictions = pl.read_parquet(checkpoint)
            require_alignment(predictions, cached)
        else:
            if prepared is None:
                prepared = prepare_days(args.data)
            predictions = predict_split(*prepared, cached, day, gap)
        record, delta = evaluate(predictions, controls[day, gap], day, gap)
        if not checkpoint.exists():
            temp_path = checkpoint.with_suffix('.parquet.tmp')
            predictions.write_parquet(temp_path)
            temp_path.replace(checkpoint)
        records.append(record)
        deltas[day, gap] = delta
        print(json.dumps(record), flush=True)
    with (args.output / 'metrics.jsonl').open('w') as log:
        for record in records:
            print(json.dumps(record), file=log)
    summary = summarize(records, deltas)
    if summary['accepted']:
        export_predictions(args.data, args.output)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
