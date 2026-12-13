"""Compare direct LightGBM regression on y and y/IDCG@10 targets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, LABELS, evaluate, read_controls, require_alignment,
    summarize,
)
from ranking.history_features import select_features
from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.idcg_regression import predict as regression_predictions
from ranking.improvements import as_of, load, prepare, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.ranking_followups import score_metrics
from ranking.text_gaps import build_train

POSITION_MATCH = '27-position-match'
EXPERIMENT_26 = '26-lexical-recency-blend'
COMPANION = 'v06'
CANDIDATE_A = '30a_reg_y'
CANDIDATE_B = '30b_reg_y_over_idcg'
IDCG_DIR = EXPERIMENTS / '06-idcg'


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


def build_frame(data):
    raw = load(data / 'train.csv.gz')
    corpus = title_corpus(raw)
    print('Preparing numeric/text features with all unlabeled train titles as the shared corpus', flush=True)
    return prepare(raw, corpus), corpus


def v06_control(train, valid, cached):
    base_train = select_features(train, 'v08')
    base_valid = select_features(valid, 'v08')
    poisson = poisson_predictions(base_train, base_valid, modes=('all', 'idcg'))
    return dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])


def group_diagnostics(valid, predictions):
    groups, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    actions = np.add.reduceat(labels > 0, starts)
    contact = np.maximum.reduceat(labels, starts) == 3
    masks = {
        'active': active,
        'contact': contact,
        'one_action': active & (actions == 1),
        'multiple_actions': active & (actions >= 2),
    }
    scores = {name: predictions[name].to_numpy() for name in (
        'v08', '15_word_history', '26_blend', CANDIDATE_A, CANDIDATE_B,
    )}
    result = {'counts': {name: int(mask.sum()) for name, mask in masks.items()}, 'metrics': {}}
    for name, score in scores.items():
        values = dcg(score) / np.where(active, ideal, 1)
        result['metrics'][name] = {
            metric: float(values[mask].mean()) if mask.any() else None
            for metric, mask in masks.items()
        }
    return result


def paired_delta(valid, first_score, second_score):
    _, _, _, dcg, ideal = group_data(valid)
    active = ideal > 0
    normalizer = np.where(active, ideal, 1)
    return (dcg(first_score) - dcg(second_score))[active] / ideal[active]


def paired_ci95_by_split(deltas):
    regular = [delta for (day, gap), delta in deltas.items() if gap == 0]
    rng = np.random.default_rng(42)
    bootstrap = np.zeros(1000)
    for delta in regular:
        draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
        bootstrap += delta[draws].mean(axis=1) / len(regular)
    return np.quantile(bootstrap, [.025, .975]).tolist()


def paired_ci95_single(delta):
    rng = np.random.default_rng(42)
    draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
    return np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()


def export_predictions(data, output, frame, corpus):
    """Export accepted standalone 30b scores, without the v06 blend."""
    past, train = build_train(frame, int(frame['day'].max()) + 1)
    raw_test = load(data / 'test.csv.gz')
    valid = as_of(prepare(raw_test, corpus), past)
    schema = {key: pl.String for key in KEYS}
    sample = pl.read_csv(data / 'sample_submission.csv', schema_overrides=schema).select(KEYS)
    order = sample.with_row_index('original_order').sort(KEYS)
    if sample.n_unique() != sample.height or not valid.select(KEYS).equals(order.select(KEYS)):
        raise ValueError('Test candidate keys differ or repeat')
    scores, _ = regression_predictions(train, valid)
    score = scores[CANDIDATE_B]
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test scores')
    result = order.with_columns(pl.Series('score', score)).sort('original_order').select(KEYS + ['score'])
    csv_path = output / 'submission-30b.csv'
    result.write_csv(csv_path)
    packed = output / 'submission-30b-top10.txt'
    import subprocess
    subprocess.run(
        [sys.executable, str(data / 'pack_submission.py'), str(csv_path),
         '--candidates', str(data / 'test.csv.gz'), '--output', str(packed)], check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / POSITION_MATCH)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from the input directories')
    args.output.mkdir(parents=True, exist_ok=True)
    log = (args.output / 'train.log').open('w')
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.__stdout__, log)
    print(f'Run: {sys.executable} -B -m ranking.idcg_regression_experiment --data {args.data} --output {args.output}', flush=True)
    print('Targets: 30a=y; 30b=y/IDCG@10; active groups only, all candidates; equal exposure weights', flush=True)
    print('Feature corpus: all unlabeled training titles; same shared v06 branch and controls', flush=True)

    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], COMPANION),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        EXPERIMENT_26: ('26_blend',),
        POSITION_MATCH: ('27_position_match',),
    })
    frame, corpus = build_frame(args.data)
    records, deltas_b, paired = [], {}, {
        '30b_vs_30a': {}, '30b_vs_v08': {}, '30b_vs_v15': {}, '30b_vs_26': {},
    }
    metrics_log = (args.output / 'metrics.jsonl').open('w')
    for day, gap in SPLITS:
        print(f'Evaluating day {day}, gap {gap}', flush=True)
        cutoff = day - gap
        past, train = build_train(frame, cutoff)
        valid = as_of(frame.filter(pl.col('day') == day), past)
        name = f'validation-day-{day}-gap-{gap}.parquet'
        cached_previous = pl.read_parquet(args.previous / name)
        require_alignment(valid, cached_previous)
        controls = pl.read_parquet(args.controls / name)
        require_alignment(controls, cached_previous)
        companion = v06_control(train, valid, cached_previous)
        if not np.array_equal(companion, controls[COMPANION].to_numpy()):
            raise ValueError(f'Computed v06 differs from experiment 27 for day {day}, gap {gap}')
        scores, train_idcg = regression_predictions(train, valid)
        predictions = controls.with_columns(
            pl.Series(CANDIDATE_A, scores[CANDIDATE_A]),
            pl.Series(CANDIDATE_B, scores[CANDIDATE_B]),
        )
        expected = expected_by_split[day, gap]
        record, delta_b = evaluate(
            predictions, expected, day, gap, candidate=CANDIDATE_B, parents=None,
        )
        record_a, delta_a = evaluate(
            predictions, expected, day, gap, candidate=CANDIDATE_A, parents=None,
        )
        record['metrics'][CANDIDATE_A] = record_a['metrics'][CANDIDATE_A]
        record['diagnostics'] = group_diagnostics(valid, predictions)
        records.append(record)
        deltas_b[day, gap] = delta_b
        paired['30b_vs_30a'][day, gap] = delta_b - delta_a
        for key, reference in (('30b_vs_v08', 'v08'), ('30b_vs_v15', '15_word_history'), ('30b_vs_26', '26_blend')):
            reference_score = predictions[reference].to_numpy()
            paired[key][day, gap] = paired_delta(valid, scores[CANDIDATE_B], reference_score)
        checkpoint = args.output / name
        temporary = checkpoint.with_suffix('.parquet.tmp')
        predictions.write_parquet(temporary)
        temporary.replace(checkpoint)
        record_line = json.dumps(record)
        metrics_log.write(record_line + '\n')
        metrics_log.flush()
        print(record_line, flush=True)
        del past, train, valid, predictions, scores, train_idcg

    summary = summarize(records, deltas_b, candidate=CANDIDATE_B)
    summary['paired_ci95'] = {name: paired_ci95_by_split(values) for name, values in paired.items()}
    summary['paired_ci95_by_split'] = {
        f'day{day}_gap{gap}': {name: paired_ci95_single(values[day, gap]) for name, values in paired.items()}
        for day, gap in SPLITS
    }
    summary['criteria'] = {
        'mean_ndcg_above_26': summary['mean_days_2_4'][CANDIDATE_B]['ndcg'] > 0.30154824966988364,
        'contact_ndcg_at_least_20b': summary['mean_days_2_4'][CANDIDATE_B]['contact_ndcg'] >= 0.37211938186230703,
        'gap_ndcg_at_least_20b': summary['gap_day_4'][CANDIDATE_B]['ndcg'] >= 0.2960029358498475,
    }
    summary['accepted'] = all(summary['criteria'].values())
    if summary['accepted']:
        export_predictions(args.data, args.output, frame, corpus)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    metrics_log.close()
    sys.stdout = original_stdout
    log.close()


if __name__ == '__main__':
    main()
