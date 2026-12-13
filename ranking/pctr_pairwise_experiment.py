"""Compare static and iteratively recomputed pCTR-position pair weights (experiment 33)."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import polars as pl

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, LABELS, evaluate, read_controls, require_alignment,
)
from ranking.history_features import select_features
from ranking.idcg_poisson import group_data
from ranking.improvements import (
    CATEGORICAL, PARAMS, as_of, arrays, lgb, load, prepare, title_corpus,
)
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_pairwise_objective import (
    fixed_pair_scale, item_order_codes, pairwise_grad_hess,
    pctr_position_baseline,
)
from ranking.text_gaps import build_train

POSITION_MATCH = '27-position-match'
EXPERIMENT_26 = '26-lexical-recency-blend'
CANDIDATE_A = '33a_static_pctr_positions'
CANDIDATE_B = '33b_recomputed_positions'
ROUNDS = 68
DATASET = 'DS Bootcamp Classic ML + LLM 27w1'


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, 'isatty', lambda: False)() for stream in self.streams)

    @property
    def encoding(self):
        return getattr(self.streams[0], 'encoding', 'utf-8')

    def fileno(self):
        return self.streams[0].fileno()


def build_source(data):
    raw = load(data / 'train.csv.gz')
    day0 = raw.filter(pl.col('day') == raw['day'].min())
    corpus = title_corpus(day0)
    print('Preparing shared v08 features with day0 title corpus', flush=True)
    return prepare(raw, corpus), corpus


def split_frames(frame, day, gap):
    past, train = build_train(frame, day - gap)
    valid = as_of(frame.filter(pl.col('day') == day), past)
    return past, train.sort(KEYS), valid.sort(KEYS)


def query_group_arrays(frame):
    search_ids = frame['search_id'].to_numpy()
    sizes = np.diff(np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1,
                          len(search_ids)]).astype(np.int64)
    starts = np.r_[0, np.cumsum(sizes[:-1])].astype(np.int64)
    return sizes, starts


def training_arrays(train):
    groups, starts, labels, _, ideals = group_data(train)
    active = ideals > 0
    row_mask = np.repeat(active, groups)
    active_frame = train.filter(pl.Series(row_mask))
    active_groups = groups[active]
    active_ideals = ideals[active]
    active_labels = labels[row_mask].astype(np.float64, copy=False)
    active_starts = np.r_[0, np.cumsum(active_groups[:-1])].astype(np.int64)
    x, names = arrays(select_features(active_frame, 'v08'))
    base = pctr_position_baseline(
        active_frame['pctr'].to_numpy(), active_frame['item_id'].to_numpy(),
        active_starts, active_groups,
    )
    item_order = item_order_codes(active_frame['item_id'].to_numpy())
    scale, eligible_pairs = fixed_pair_scale(
        active_labels, active_starts, active_groups, active_ideals, base, item_order,
    )
    return (x, names, active_labels, active_starts, active_groups,
            active_ideals, base, item_order, scale, eligible_pairs)


def fit_variant(train, valid, *, dynamic_rank, variant, fold_name):
    (x, names, labels, starts, groups, ideals, base, item_order,
     scale, pair_count) = training_arrays(train)
    vx, _ = arrays(select_features(valid, 'v08'))
    dataset = lgb.Dataset(
        x, label=labels, feature_name=names, categorical_feature=CATEGORICAL,
        free_raw_data=False, init_score=None, params=PARAMS,
    )
    dataset.construct()
    if dataset.get_init_score() is not None:
        raise ValueError('Dataset.init_score must remain unset; b is supplied in the objective')

    def objective(predictions, _dataset):
        return pairwise_grad_hess(
            predictions, labels, starts, groups, ideals, base, item_order,
            scale, dynamic_rank=dynamic_rank,
        )

    started = time.monotonic()
    last_report = 0

    def report_progress(env):
        nonlocal last_report
        completed = env.iteration + 1
        if completed == ROUNDS or completed - last_report >= 8:
            elapsed = max(time.monotonic() - started, 1e-6)
            rate = completed / elapsed
            eta = max(0.0, ROUNDS - completed) / max(rate, 1e-6)
            print(
                f'{variant} {fold_name} iter={completed}/{ROUNDS} '
                f'rounds_per_sec={rate:.3f} eta_min={eta / 60:.2f} '
                f'active_rows={len(labels)} active_groups={len(groups)} '
                f'weighted_pairs={pair_count}', flush=True,
            )
            last_report = completed

    params = dict(
        PARAMS, objective=objective, boost_from_average=False,
    )
    model = lgb.train(
        params, dataset, num_boost_round=ROUNDS,
        callbacks=[report_progress],
    )
    fscore = model.predict(vx, raw_score=True)
    valid_groups, valid_starts = query_group_arrays(valid)
    valid_base = pctr_position_baseline(
        valid['pctr'].to_numpy(), valid['item_id'].to_numpy(),
        valid_starts, valid_groups,
    )
    score = valid_base + fscore
    if len(score) != valid.height or not np.isfinite(score).all():
        raise ValueError(f'{variant} produced invalid raw b+F scores')
    return score, model, scale, pair_count


def paired_delta(valid, first_score, second_score):
    _, _, _, dcg, ideal = group_data(valid)
    active = ideal > 0
    return (dcg(first_score) - dcg(second_score))[active] / ideal[active]


def ci95(delta, seed=42):
    if len(delta) == 0:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
    return np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()


def summary_for(records, deltas):
    regular = [record['metrics'] for record in records if record['gap'] == 0]
    gap_metrics = next(record['metrics'] for record in records if record['gap'] == 3)
    means = {
        name: {
            metric: float(np.mean([m[name][metric] for m in regular]))
            for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')
        }
        for name in regular[0]
    }
    rng = np.random.default_rng(42)
    pooled = np.zeros(1000)
    regular_deltas = [delta for (_, gap), delta in deltas.items() if gap == 0]
    for delta in regular_deltas:
        draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
        pooled += delta[draws].mean(axis=1) / len(regular_deltas)
    pooled_ci = np.quantile(pooled, [.025, .975]).tolist()
    candidate = means[CANDIDATE_B]
    criteria = {
        'mean_ndcg_above_26': candidate['ndcg'] > 0.30154824966988364,
        'contact_ndcg_at_least_20b': candidate['contact_ndcg'] >= 0.37211938186230703,
        'gap_ndcg_at_least_20b': gap_metrics[CANDIDATE_B]['ndcg'] >= 0.2960029358498475,
    }
    return {
        'mean_days_2_4': means, 'gap_day_4': gap_metrics,
        'paired_ci95_33b_minus_33a_regular': pooled_ci,
        'paired_ci95_by_split': {
            f'day{day}_gap{gap}': ci95(delta)
            for (day, gap), delta in deltas.items()
        },
        'criteria': criteria, 'accepted': all(criteria.values()),
    }


def export_test(data, output, frame, corpus):
    past, train = build_train(frame, int(frame['day'].max()) + 1)
    raw_test = load(data / 'test.csv.gz')
    valid = as_of(prepare(raw_test, corpus), past).sort(KEYS)
    model_score, _, _, _ = fit_variant(
        train.sort(KEYS), valid, dynamic_rank=True, variant=CANDIDATE_B,
        fold_name='full-train',
    )
    order = pl.read_csv(
        data / 'sample_submission.csv', schema_overrides={key: pl.String for key in KEYS}
    ).select(KEYS).with_row_index('original_order').sort(KEYS)
    if (order.select(KEYS).n_unique() != order.height
            or not valid.select(KEYS).equals(order.select(KEYS))):
        raise ValueError('Test row keys do not match sample submission')
    predictions = order.with_columns(pl.Series('score', model_score)).sort('original_order').select(KEYS + ['score'])
    if not predictions['score'].is_finite().all():
        raise ValueError('Non-finite test scores')
    csv_path = output / 'submission-33b.csv'
    predictions.write_csv(csv_path)
    packed = output / 'submission-33b-top10.txt'
    subprocess.run(
        [sys.executable, str(data / 'pack_submission.py'), str(csv_path),
         '--candidates', str(data / 'test.csv.gz'), '--output', str(packed)], check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(DATASET))
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / POSITION_MATCH)
    parser.add_argument('--output', type=Path, default=EXPERIMENTS / '33-pctr-pairwise')
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from controls and previous predictions')
    args.output.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    log = (args.output / 'train.log').open('a')
    sys.stdout = Tee(sys.__stdout__, log)
    print(f'Run: {sys.executable} -B -m ranking.pctr_pairwise_experiment --data {args.data} --output {args.output}', flush=True)
    print('33a ranks positions by fixed b; 33b recomputes by b+F each tree.', flush=True)
    print('Both export raw b+F; no Dataset.init_score; shared initial-b mean pair divisor.', flush=True)
    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], 'v06'),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        EXPERIMENT_26: ('26_blend',),
        POSITION_MATCH: ('27_position_match',),
    })
    frame, corpus = build_source(args.data)
    records, deltas = [], {}
    metrics_path = args.output / 'metrics.jsonl'
    with metrics_path.open('w') as metrics_log:
        for day, gap in SPLITS:
            print(f'Evaluating day {day}, gap {gap}', flush=True)
            name = f'validation-day-{day}-gap-{gap}.parquet'
            checkpoint = args.output / name
            cached = pl.read_parquet(args.previous / name)
            controls = pl.read_parquet(args.controls / name)
            require_alignment(controls, cached)
            if checkpoint.exists():
                predictions = pl.read_parquet(checkpoint)
                require_alignment(predictions, cached)
                if not predictions.select(controls.columns).equals(controls):
                    raise ValueError(f'Checkpoint controls differ for day {day}, gap {gap}')
                _, _, valid = split_frames(frame, day, gap)
                diagnostic_path = args.output / f'diagnostics-day-{day}-gap-{gap}.json'
                if not diagnostic_path.exists():
                    raise ValueError('Checkpoint is missing its frozen training diagnostics')
                training_diagnostic = json.loads(diagnostic_path.read_text())
            else:
                _, train, valid = split_frames(frame, day, gap)
                print('33a: frozen pCTR-based position weights', flush=True)
                a_score, _, scale_a, pairs_a = fit_variant(
                    train, valid, dynamic_rank=False, variant=CANDIDATE_A,
                    fold_name=f'day{day}-gap{gap}',
                )
                print('33b: recompute position weights from b+F each iteration', flush=True)
                b_score, _, scale_b, pairs_b = fit_variant(
                    train, valid, dynamic_rank=True, variant=CANDIDATE_B,
                    fold_name=f'day{day}-gap{gap}',
                )
                if not math.isclose(scale_a, scale_b, rel_tol=0, abs_tol=0):
                    raise ValueError('33a/33b fixed pair divisor differs')
                train_groups, _, _, _, train_ideals = group_data(train)
                active_rows = int(np.repeat(train_ideals > 0, train_groups).sum())
                active_groups = int((train_ideals > 0).sum())
                training_diagnostic = {
                    'active_rows': active_rows,
                    'active_groups': active_groups,
                    'eligible_pair_count_under_initial_b': int(pairs_a),
                    'fixed_initial_pair_divisor': float(scale_a),
                }
                diagnostic_path = args.output / f'diagnostics-day-{day}-gap-{gap}.json'
                diagnostic_path.write_text(json.dumps(training_diagnostic, indent=2) + '\n')
                predictions = controls.with_columns(
                    pl.Series(CANDIDATE_A, a_score), pl.Series(CANDIDATE_B, b_score)
                )
                checkpoint_tmp = checkpoint.with_suffix('.parquet.tmp')
                predictions.write_parquet(checkpoint_tmp)
                checkpoint_tmp.replace(checkpoint)
                print(json.dumps({'day': day, 'gap': gap, **training_diagnostic}), flush=True)
            require_alignment(valid, cached)
            expected = expected_by_split[day, gap]
            record, delta_b = evaluate(
                predictions, expected, day, gap, candidate=CANDIDATE_B, parents=None,
            )
            record_a, delta_a = evaluate(
                predictions, expected, day, gap, candidate=CANDIDATE_A, parents=None,
            )
            record['metrics'][CANDIDATE_A] = record_a['metrics'][CANDIDATE_A]
            record['training'] = training_diagnostic
            delta_ab = paired_delta(valid, predictions[CANDIDATE_B].to_numpy(),
                                    predictions[CANDIDATE_A].to_numpy())
            record['paired_33b_minus_33a'] = {
                'mean_ndcg_delta': float(delta_ab.mean()) if len(delta_ab) else None,
                'ci95': ci95(delta_ab), 'active_searches': int(len(delta_ab)),
            }
            records.append(record)
            deltas[day, gap] = delta_ab
            line = json.dumps(record)
            metrics_log.write(line + '\n')
            metrics_log.flush()
            print(line, flush=True)
    summary = summary_for(records, deltas)
    if summary['accepted']:
        export_test(args.data, args.output, frame, corpus)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    sys.stdout = original_stdout
    log.close()


if __name__ == '__main__':
    main()
