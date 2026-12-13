"""A/B test peer-title similarity in the lexical-recency blend (experiment 34)."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, LABELS, evaluate, read_controls, require_alignment,
)
from ranking.history_features import lexical, select_features
from ranking.idcg_poisson import group_data
from ranking.improvements import as_of, arrays, load, prepare, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.peer_title_similarity import (
    FEATURE, day0_idf_corpus, peer_title_similarity,
)
from ranking.ranking_followups import (
    CatBoostRanker, Pool, RANK_LOSS, group_index, score_metrics, standardized,
)
from ranking.text_gaps import build_train

POSITION_MATCH = '27-position-match'
EXPERIMENT_26 = '26-lexical-recency-blend'
FEATURES_DIR = EXPERIMENTS / '20-23-features'
CANDIDATE = '34_peer_title_similarity_blend'
BRANCH_A = '34a_branch_a'
BRANCH_B = '34b_branch_b'
CAT_A = 'catboost_23_replay'
CAT_B = 'catboost_34'
BRANCH_A_CONTROL = '23_lexical'
FINAL_A_CONTROL = '26_blend'
RECENCY = '20_recency'
COMPANION = 'v06'
ROUNDS = 160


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


def prepare_source(data):
    raw = load(data / 'train.csv.gz')
    day0 = raw.filter(pl.col('day') == raw['day'].min())
    all_title_corpus = title_corpus(raw)
    lex_title_corpus = title_corpus(day0)
    idf_corpus = day0_idf_corpus(day0)
    print(
        f'Frozen IDF from title_corpus(day0): N={idf_corpus["n"]}, '
        f'vocabulary={len(idf_corpus["df"])}', flush=True,
    )
    base = prepare(raw, all_title_corpus).hstack(lexical(raw, lex_title_corpus))
    peer = peer_title_similarity(raw, idf_corpus)
    source = base.hstack(peer)
    del raw, base, peer
    return source, idf_corpus


def split_frames(source, day, gap):
    cutoff = day - gap
    past, train = build_train(source, cutoff)
    valid = as_of(source.filter(pl.col('day') == day), past)
    return past, train, valid.sort(KEYS)


def catboost_rank(train, valid, *, tag, model_number, total_models, prior_seconds):
    groups, starts, indices = group_index(train)
    target = train['target'].to_numpy()
    active = np.repeat(np.maximum.reduceat(target, starts) > 0, groups)
    rows = np.flatnonzero(active)
    x, names = arrays(train)
    vx, valid_names = arrays(valid)
    if names != valid_names:
        raise ValueError(f'{tag}: train and valid feature columns/order differ')
    pool = Pool(x[rows], label=target[rows], group_id=indices[rows], feature_names=names)
    before = time.monotonic()
    if prior_seconds:
        eta = (total_models - model_number) * float(np.mean(prior_seconds))
        eta_text = f'{eta / 60:.1f} min'
    else:
        eta_text = 'measuring first fit'
    print(
        f'Start CatBoost {tag}: model {model_number}/{total_models}, '
        f'active_rows={len(rows)}, active_groups={int((np.maximum.reduceat(target, starts) > 0).sum())}, '
        f'ETA={eta_text}', flush=True,
    )
    model = CatBoostRanker(
        loss_function=RANK_LOSS, iterations=ROUNDS, depth=6,
        learning_rate=.1, thread_count=6, random_seed=42,
        allow_writing_files=False, verbose=20,
    )
    model.fit(pool)
    elapsed = time.monotonic() - before
    raw_score = model.predict(vx, ntree_end=ROUNDS)
    rank_score = standardized(raw_score, group_index(valid)[0])
    print(
        f'Finished CatBoost {tag}: fit_sec={elapsed:.1f}, '
        f'rows_per_sec={len(rows) / max(elapsed, 1e-6):.0f}', flush=True,
    )
    return rank_score, elapsed


def assert_close_exact(actual, expected, description):
    if not np.array_equal(actual, expected):
        max_abs = float(np.max(np.abs(actual - expected)))
        raise ValueError(f'{description} failed exact rowwise replay (max_abs={max_abs:.3g})')


def paired_delta(valid, score, reference):
    _, _, _, dcg, ideal = group_data(valid)
    active = ideal > 0
    return (dcg(score) - dcg(reference))[active] / ideal[active]


def paired_contact_delta(valid, score, reference):
    _, starts, labels, dcg, ideal = group_data(valid)
    contact = np.maximum.reduceat(labels, starts) == 3
    normalizer = np.where(ideal > 0, ideal, 1.0)
    return (dcg(score) - dcg(reference))[contact] / normalizer[contact]


def paired_ci(delta, seed=42):
    if not len(delta):
        return None
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
    return np.quantile(delta[draw].mean(axis=1), [.025, .975]).tolist()


def top10_movement(valid, first_score, second_score):
    groups, starts, labels, _, ideal = group_data(valid)
    item_ids = valid['item_id'].to_numpy()
    contact = np.maximum.reduceat(labels, starts) == 3
    active = ideal > 0
    changed = np.zeros(len(groups), dtype=np.float64)
    for group, (start, size) in enumerate(zip(starts, groups)):
        end = start + size
        first = np.lexsort((item_ids[start:end], -first_score[start:end]))[:min(10, size)]
        second = np.lexsort((item_ids[start:end], -second_score[start:end]))[:min(10, size)]
        changed[group] = 1.0 - len(set(first.tolist()) & set(second.tolist())) / max(1, min(10, size))
    return {
        'searches': int(len(groups)),
        'mean_top10_turnover': float(changed.mean()) if len(changed) else None,
        'active_searches': int(active.sum()),
        'active_mean_top10_turnover': float(changed[active].mean()) if active.any() else None,
        'contact_searches': int(contact.sum()),
        'contact_mean_top10_turnover': float(changed[contact].mean()) if contact.any() else None,
    }


def feature_coverage(valid, feature_values):
    finite = np.isfinite(feature_values)
    groups, starts, _, _, _ = group_data(valid)
    row_finite = float(finite.mean()) if len(finite) else 0.0
    row_nonzero = float((feature_values[finite] != 0).mean()) if finite.any() else 0.0
    any_finite = np.maximum.reduceat(finite, starts) if len(groups) else np.array([], dtype=bool)
    varying = np.zeros(len(groups), dtype=bool)
    for g, (start, size) in enumerate(zip(starts, groups)):
        vals = feature_values[start:start + size]
        vals = vals[np.isfinite(vals)]
        varying[g] = len(vals) > 1 and np.any(vals != vals[0])
    return {
        'rows': int(len(feature_values)), 'finite_rows': int(finite.sum()),
        'finite_row_share': row_finite, 'nonzero_finite_row_share': row_nonzero,
        'searches': int(len(groups)), 'searches_with_finite': int(any_finite.sum()),
        'searches_with_varying_feature': int(varying.sum()),
    }


def summarize(records, paired):
    regular = [record['metrics'] for record in records if record['gap'] == 0]
    gap_metrics = next(record['metrics'] for record in records if record['gap'] == 3)
    means = {
        version: {
            metric: float(np.mean([day[version][metric] for day in regular]))
            for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')
        }
        for version in regular[0]
    }
    regular_delta = [delta for (day, gap), delta in paired['final_vs_26'].items() if gap == 0]
    rng = np.random.default_rng(42)
    pooled = np.zeros(1000)
    for delta in regular_delta:
        draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
        pooled += delta[draws].mean(axis=1) / len(regular_delta)
    regular_contact = [
        delta for (day, gap), delta in paired['final_vs_26_contact'].items() if gap == 0
    ]
    pooled_contact = np.zeros(1000)
    for delta in regular_contact:
        draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
        pooled_contact += delta[draws].mean(axis=1) / len(regular_contact)
    criteria = {
        'mean_ndcg_above_26': means[CANDIDATE]['ndcg'] > 0.30154824966988364,
        'contact_ndcg_at_least_20b': means[CANDIDATE]['contact_ndcg'] >= 0.37211938186230703,
        'gap_ndcg_at_least_20b': gap_metrics[CANDIDATE]['ndcg'] >= 0.2960029358498475,
    }
    paired_by_split = {
        f'day{day}_gap{gap}': {
            name: paired_ci(grouped[(day, gap)])
            for name, grouped in paired.items()
        }
        for day, gap in SPLITS
    }
    pooled_branch = np.zeros(1000)
    regular_branch = [
        paired['branch_b_minus_a'][split] for split in SPLITS if split[1] == 0
    ]
    for delta in regular_branch:
        draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
        pooled_branch += delta[draws].mean(axis=1) / len(regular_branch)
    return {
        'mean_days_2_4': means,
        'gap_day_4': gap_metrics,
        'paired_ci95_final_vs_26_regular': np.quantile(pooled, [.025, .975]).tolist(),
        'paired_ci95_branch_b_minus_a_regular': np.quantile(pooled_branch, [.025, .975]).tolist(),
        'paired_contact_ci95_final_vs_26_regular': np.quantile(pooled_contact, [.025, .975]).tolist(),
        'paired_ci95_by_split': paired_by_split,
        'criteria': criteria, 'accepted': all(criteria.values()),
    }


def export_predictions(data, csv_path, branch, recency, idf_corpus=None):
    raw = load(data / 'train.csv.gz')
    day0 = raw.filter(pl.col('day') == raw['day'].min())
    if idf_corpus is None:
        idf_corpus = day0_idf_corpus(day0)
    corpus = title_corpus(raw)
    train_source = prepare(raw, corpus).hstack(
        lexical(raw, title_corpus(day0))
    ).hstack(peer_title_similarity(raw, idf_corpus))
    _, train = build_train(train_source, int(train_source['day'].max()) + 1)
    test = load(data / 'test.csv.gz')
    valid = as_of(
        prepare(test, corpus).hstack(
            lexical(test, title_corpus(day0))
        ).hstack(peer_title_similarity(test, idf_corpus)), train_source,
    ).sort(KEYS)
    features_train = select_features(train.drop(FEATURE), '23_lexical').hstack(train.select(FEATURE))
    features_valid = select_features(valid.drop(FEATURE), '23_lexical').hstack(valid.select(FEATURE))
    rank, _ = catboost_rank(
        features_train, features_valid, tag='34b full-train export',
        model_number=1, total_models=1, prior_seconds=[],
    )
    # 20b and 06 are the standalone score branches used in the frozen formula.
    schema = {key: pl.String for key in KEYS}
    sample = pl.read_csv(data / 'sample_submission.csv', schema_overrides=schema).select(KEYS)
    test_keys = valid.select(KEYS)
    v06 = pl.read_csv(branch, schema_overrides=schema).sort(KEYS)
    v20 = pl.read_csv(recency, schema_overrides=schema).sort(KEYS)
    if (sample.n_unique() != sample.height or not test_keys.equals(sample.sort(KEYS))
            or not v06.select(KEYS).equals(sample.sort(KEYS))
            or not v20.select(KEYS).equals(sample.sort(KEYS))):
        raise ValueError('Test/sample keys differ while exporting accepted model')
    score = .5 * v20['score'].to_numpy() + .5 * (
        .75 * rank + .25 * v06['score'].to_numpy()
    )
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test blend')
    result = sample.with_row_index('original_order').sort(KEYS).with_columns(
        pl.Series('score', score)
    ).sort('original_order').select(KEYS + ['score'])
    result.write_csv(csv_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('DS Bootcamp Classic ML + LLM 27w1'))
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / POSITION_MATCH)
    parser.add_argument('--output', type=Path, default=EXPERIMENTS / '34-peer-title-similarity')
    parser.add_argument('--export-only', action='store_true')
    parser.add_argument('--idcg-csv', type=Path, default=EXPERIMENTS / '06-idcg' / 'submission-idcg.csv')
    parser.add_argument('--recency-csv', type=Path, default=FEATURES_DIR / 'submission-history-recency.csv')
    args = parser.parse_args()
    if args.export_only:
        args.output.mkdir(parents=True, exist_ok=True)
        export_predictions(
            args.data, args.output / 'submission-34.csv', args.idcg_csv, args.recency_csv,
        )
        return
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from controls and previous predictions')
    args.output.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    log = (args.output / 'train.log').open('a')
    sys.stdout = Tee(sys.__stdout__, log)
    print(f'Run: {sys.executable} -B -m ranking.peer_title_similarity_experiment --data {args.data} --output {args.output}', flush=True)
    print('Feature: mean IDF-weighted Jaccard against top3 eligible peers by pCTR.', flush=True)
    print('A/B use v23 lexical features, CatBoost YetiRank top10, 160 rounds, shared rows/order.', flush=True)
    source, idf_corpus = prepare_source(args.data)
    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], COMPANION),
        '20-23-features': (*CONTROLS['20-23-features'], BRANCH_A_CONTROL),
        EXPERIMENT_26: (FINAL_A_CONTROL,),
        POSITION_MATCH: ('27_position_match',),
    })
    records, paired = [], {
        'branch_b_minus_a': {}, 'final_vs_26': {}, 'final_vs_26_contact': {},
    }
    model_times = []
    metrics_path = args.output / 'metrics.jsonl'
    with metrics_path.open('w') as metrics_log:
        for split_index, (day, gap) in enumerate(SPLITS):
            print(f'Evaluating day {day}, gap {gap}', flush=True)
            name = f'validation-day-{day}-gap-{gap}.parquet'
            checkpoint = args.output / name
            previous = pl.read_parquet(args.previous / name)
            controls = pl.read_parquet(args.controls / name)
            require_alignment(controls, previous)
            _, train, valid = split_frames(source, day, gap)
            require_alignment(valid, previous)
            feature_values = valid[FEATURE].to_numpy().astype(np.float32, copy=False)
            if checkpoint.exists():
                predictions = pl.read_parquet(checkpoint)
                require_alignment(predictions, previous)
                if not predictions.select(controls.columns).equals(controls):
                    raise ValueError(f'Checkpoint controls differ for day {day}, gap {gap}')
                saved_feature = predictions[FEATURE].to_numpy().astype(np.float32, copy=False)
                if not np.array_equal(saved_feature, feature_values, equal_nan=True):
                    raise ValueError(f'Checkpoint feature differs for day {day}, gap {gap}')
            else:
                coverage = feature_coverage(valid, feature_values)
                print(f'Feature preflight day={day} gap={gap}: {json.dumps(coverage)}', flush=True)
                matrix_a_train = select_features(train.drop(FEATURE), '23_lexical')
                matrix_a_valid = select_features(valid.drop(FEATURE), '23_lexical')
                if FEATURE in matrix_a_train.columns or FEATURE in matrix_a_valid.columns:
                    raise ValueError('A baseline matrix unexpectedly contains candidate feature')
                matrix_b_train = matrix_a_train.hstack(train.select(FEATURE))
                matrix_b_valid = matrix_a_valid.hstack(valid.select(FEATURE))
                model_number = split_index * 2 + 1
                c_a, elapsed = catboost_rank(
                    matrix_a_train, matrix_a_valid,
                    tag=f'{BRANCH_A_CONTROL}/day{day}-gap{gap}',
                    model_number=model_number, total_models=len(SPLITS) * 2,
                    prior_seconds=model_times,
                )
                model_times.append(elapsed)
                s06 = controls[COMPANION].to_numpy()
                s20 = controls[RECENCY].to_numpy()
                archived23 = controls[BRANCH_A_CONTROL].to_numpy()
                archived26 = controls[FINAL_A_CONTROL].to_numpy()
                branch_a = .75 * c_a + .25 * s06
                assert_close_exact(branch_a, archived23, f'Archived #23 replay day{day}/gap{gap}')
                final_a = .5 * s20 + .5 * branch_a
                assert_close_exact(final_a, archived26, f'Archived #26 replay day{day}/gap{gap}')
                c_b, elapsed = catboost_rank(
                    matrix_b_train, matrix_b_valid,
                    tag=f'{CANDIDATE}/day{day}-gap{gap}',
                    model_number=model_number + 1, total_models=len(SPLITS) * 2,
                    prior_seconds=model_times,
                )
                model_times.append(elapsed)
                branch_b = .75 * c_b + .25 * s06
                final_b = .5 * s20 + .5 * branch_b
                algebraic = archived26 + .375 * (c_b - c_a)
                if not np.allclose(final_b, algebraic, rtol=0, atol=1e-14):
                    raise ValueError('Candidate blend disagrees with paired algebraic delta')
                predictions = controls.with_columns(
                    pl.Series(CAT_A, c_a), pl.Series(BRANCH_A, branch_a),
                    pl.Series(CAT_B, c_b), pl.Series(BRANCH_B, branch_b),
                    pl.Series(FEATURE, feature_values), pl.Series(CANDIDATE, final_b),
                )
                temp = checkpoint.with_suffix('.parquet.tmp')
                predictions.write_parquet(temp)
                temp.replace(checkpoint)

            feature_values = predictions[FEATURE].to_numpy().astype(np.float32, copy=False)
            expected = expected_by_split[day, gap]
            record, _ = evaluate(
                predictions, expected, day, gap, candidate=CANDIDATE, parents=None,
            )
            branch_delta = paired_delta(
                valid, predictions[BRANCH_B].to_numpy(), predictions[BRANCH_A].to_numpy()
            )
            final_delta = paired_delta(
                valid, predictions[CANDIDATE].to_numpy(), predictions[FINAL_A_CONTROL].to_numpy()
            )
            record['paired_branch_b_minus_a'] = {
                'mean_ndcg_delta': float(branch_delta.mean()) if len(branch_delta) else None,
                'ci95': paired_ci(branch_delta), 'active_searches': int(len(branch_delta)),
            }
            record['paired_final_vs_26'] = {
                'mean_ndcg_delta': float(final_delta.mean()) if len(final_delta) else None,
                'ci95': paired_ci(final_delta), 'active_searches': int(len(final_delta)),
            }
            contact_delta = paired_contact_delta(
                valid, predictions[CANDIDATE].to_numpy(), predictions[FINAL_A_CONTROL].to_numpy()
            )
            record['paired_contact_final_vs_26'] = {
                'mean_contact_ndcg_delta': float(contact_delta.mean()) if len(contact_delta) else None,
                'ci95': paired_ci(contact_delta), 'contact_searches': int(len(contact_delta)),
            }
            branch_metric_values, _ = score_metrics(
                valid,
                {
                    'v08': predictions['v08'].to_numpy(),
                    BRANCH_A: predictions[BRANCH_A].to_numpy(),
                    BRANCH_B: predictions[BRANCH_B].to_numpy(),
                },
                {}, reference='v08',
            )
            record['branch_metrics'] = {
                name: branch_metric_values[name] for name in (BRANCH_A, BRANCH_B)
            }
            record['feature_coverage'] = feature_coverage(valid, feature_values)
            record['top10_movement_vs_26'] = top10_movement(
                valid, predictions[FINAL_A_CONTROL].to_numpy(), predictions[CANDIDATE].to_numpy()
            )
            records.append(record)
            paired['branch_b_minus_a'][day, gap] = branch_delta
            paired['final_vs_26'][day, gap] = final_delta
            paired['final_vs_26_contact'][day, gap] = contact_delta
            line = json.dumps(record)
            metrics_log.write(line + '\n')
            metrics_log.flush()
            print(line, flush=True)
    summary = summarize(records, paired)
    if summary['accepted']:
        import subprocess

        csv_path = args.output / 'submission-34.csv'
        export_predictions(
            args.data, csv_path, args.idcg_csv, args.recency_csv, idf_corpus,
        )
        subprocess.run(
            [sys.executable, str(args.data / 'pack_submission.py'), str(csv_path),
             '--candidates', str(args.data / 'test.csv.gz'),
             '--output', str(args.output / 'submission-34-top10.txt')], check=True,
        )
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    sys.stdout = original_stdout
    log.close()


if __name__ == '__main__':
    main()
