"""Matched experiment 36: add smoothed similar-item contact rate to #34."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl

from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, evaluate, read_controls, require_alignment,
)
from ranking.history_features import lexical, select_features
from ranking.idcg_poisson import group_data
from ranking.improvements import as_of, arrays, load, prepare, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.peer_title_similarity import day0_idf_corpus, peer_title_similarity
from ranking.similar_item_contact_rate import (
    FEATURE, GROUP_TOKEN, attach_contact_groups, day0_token_document_frequency,
    group_contact_rate,
)
from ranking.ranking_followups import (
    CatBoostRanker, Pool, RANK_LOSS, group_index, score_metrics, standardized,
)
from ranking.text_gaps import build_train

BASELINE_DIR = EXPERIMENTS / '34-peer-title-similarity'
FEATURES_DIR = EXPERIMENTS / '20-23-features'
RUN_DIR = EXPERIMENTS / '36-similar-item-contact-rate'
PREVIOUS = EXPERIMENTS / '03-pctr-blend'
VARIANT = '36_similar_item_contact_rate_blend'
CAT_A = 'catboost_34'
SCORE_A = '34_peer_title_similarity_blend'
CAT_B = 'catboost_36'
BRANCH_B = '36b_branch_b'
PEER = 'peer_title_similarity'
V06 = 'v06'
V20 = '20_recency'
ROUNDS = 160
EXPECTED_VALID_FINITE = {(2, 0): 450185, (3, 0): 508111, (4, 0): 552252, (4, 3): 369803}
EXPECTED_VARYING_CONTACTS = {(2, 0): 264, (3, 0): 234, (4, 0): 266, (4, 3): 234}
GATES = {
    'mean_ndcg_above_34': 0.3016471509280039,
    'contact_ndcg_at_least_34': 0.37300848391847,
    'gap_ndcg_at_least_34': 0.2969477598798886,
}
LEGACY_GATES = {
    'mean_ndcg_above_26': 0.30154824966988364,
    'contact_ndcg_at_least_20b': 0.37211938186230703,
    'gap_ndcg_at_least_20b': 0.2960029358498475,
}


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


def prepare_source(data, output):
    raw_path = data / 'train.csv.gz'
    raw = load(raw_path)
    feature_cache = output / 'contact-rate-train.parquet'
    diagnostics_path = output / 'contact-rate-diagnostics.json'
    cache_hash = sha256()
    for path in (raw_path, Path(__file__).with_name('similar_item_contact_rate.py')):
        file_hash = sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                file_hash.update(block)
        cache_hash.update(path.name.encode('utf-8'))
        cache_hash.update(file_hash.digest())
    cache_fingerprint = cache_hash.hexdigest()
    saved_diagnostics = json.loads(diagnostics_path.read_text()) if diagnostics_path.exists() else {}
    cache_matches = saved_diagnostics.get('cache_fingerprint') == cache_fingerprint
    if feature_cache.exists() and cache_matches:
        features = pl.read_parquet(feature_cache)
        if features.height != raw.height or features.columns != [FEATURE, GROUP_TOKEN]:
            raise ValueError('Saved train contact feature cache does not align with raw rows')
        diagnostics = saved_diagnostics
        print(f'Reusing cached contact feature: {feature_cache}', flush=True)
    else:
        df = day0_token_document_frequency(raw, log=lambda message: print(message, flush=True))
        mapped = attach_contact_groups(raw, df)
        values = np.full(mapped.height, np.nan, dtype=np.float32)
        indexed = mapped.with_row_index('_position')
        by_day = {}
        for day in sorted(mapped['day'].unique().to_list()):
            batch = indexed.filter(pl.col('day') == day)
            positions = batch['_position'].to_numpy().astype(np.int64, copy=False)
            history = mapped.filter(pl.col('day') < day)
            rates, day_diagnostics = group_contact_rate(
                batch.drop('_position'), history, return_diagnostics=True
            )
            values[positions] = rates.to_numpy()
            by_day[str(day)] = day_diagnostics
        features = pl.DataFrame({FEATURE: values}).with_columns(mapped[GROUP_TOKEN])
        diagnostics = {
            'cache_fingerprint': cache_fingerprint,
            'mapping_pairs': len(df),
            'eligible_groups': sum(value >= 20 for value in df.values()),
            'training_by_day': by_day,
        }
        feature_tmp = feature_cache.with_suffix('.parquet.tmp')
        diagnostics_tmp = diagnostics_path.with_suffix('.json.tmp')
        features.write_parquet(feature_tmp)
        diagnostics_tmp.write_text(json.dumps(diagnostics, indent=2) + '\n')
        feature_tmp.replace(feature_cache)
        diagnostics_tmp.replace(diagnostics_path)
    day0 = raw.filter(pl.col('day') == 0)
    all_title_corpus = title_corpus(raw)
    lex_title_corpus = title_corpus(day0)
    idf_corpus = day0_idf_corpus(day0)
    print(
        f'Frozen peer IDF: N={idf_corpus["n"]}, '
        f'vocabulary={len(idf_corpus["df"])}', flush=True,
    )
    base = prepare(raw, all_title_corpus).hstack(lexical(raw, lex_title_corpus))
    peer = peer_title_similarity(raw, idf_corpus)
    raw = raw.with_columns(features[FEATURE], features[GROUP_TOKEN])
    source = base.hstack(peer).hstack(raw.select(FEATURE, GROUP_TOKEN))
    del raw, base, peer, day0
    return source, diagnostics


def split_frames(source, day, gap):
    cutoff = day - gap
    past, train = build_train(source, cutoff)
    valid_rows = source.filter(pl.col('day') == day)
    valid = as_of(valid_rows, past)
    rate, diagnostics = group_contact_rate(valid, past, return_diagnostics=True)
    valid = valid.with_columns(rate)
    return past, train, valid.sort(KEYS), diagnostics


def catboost_rank(train, valid, *, fold_name, model_number, prior_seconds):
    groups, _, indices = group_index(train)
    target = train['target'].to_numpy()
    active = np.repeat(np.maximum.reduceat(target, np.r_[0, np.cumsum(groups[:-1])]) > 0, groups)
    rows = np.flatnonzero(active)
    x, names = arrays(train)
    vx, valid_names = arrays(valid)
    if names != valid_names:
        raise ValueError(f'{fold_name}: train/valid feature order differs')
    pool = Pool(x[rows], label=target[rows], group_id=indices[rows], feature_names=names)
    before = time.monotonic()
    eta = float(np.mean(prior_seconds)) if prior_seconds else None
    print(
        f'Start CatBoost {fold_name}, model {model_number}/{len(SPLITS)}, '
        f'active_rows={len(rows)}, active_groups={int((np.maximum.reduceat(target, np.r_[0, np.cumsum(groups[:-1])]) > 0).sum())}, '
        f'ETA={eta / 60:.1f} min' if eta is not None else
        f'Start CatBoost {fold_name}, model {model_number}/{len(SPLITS)}, '
        f'active_rows={len(rows)}, ETA=measuring first fit',
        flush=True,
    )
    model = CatBoostRanker(
        loss_function=RANK_LOSS, iterations=ROUNDS, depth=6,
        learning_rate=.1, thread_count=6, random_seed=42,
        allow_writing_files=False, verbose=20,
    )
    model.fit(pool)
    elapsed = time.monotonic() - before
    raw_score = model.predict(vx, ntree_end=ROUNDS)
    result = standardized(raw_score, group_index(valid)[0])
    print(f'Finished CatBoost {fold_name}: fit_sec={elapsed:.1f}', flush=True)
    del x, vx, pool, model
    return result, elapsed


def assert_exact(actual, expected, description):
    if not np.array_equal(actual, expected):
        max_abs = float(np.max(np.abs(actual - expected)))
        raise ValueError(f'{description} failed exact rowwise check (max_abs={max_abs:.3g})')


def archived_a(controls, day, gap):
    c34 = controls[CAT_A].to_numpy()
    v06 = controls[V06].to_numpy()
    v20 = controls[V20].to_numpy()
    archived = controls[SCORE_A].to_numpy()
    branch = .75 * c34 + .25 * v06
    replay = .5 * v20 + .5 * branch
    assert_exact(replay, archived, f'Archived #34 blend replay day{day}/gap{gap}')
    return c34, archived


def paired_delta(valid, score, reference, *, contacts=False):
    _, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    if contacts:
        selected = np.maximum.reduceat(labels, starts) == 3
    else:
        selected = active
    normalizer = np.where(ideal > 0, ideal, 1.0)
    return (dcg(score) - dcg(reference))[selected] / normalizer[selected]


def paired_ci(delta, seed=42):
    if not len(delta):
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
    return np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()


def feature_coverage(valid, values):
    finite = np.isfinite(values)
    groups = group_index(valid)[0]
    starts = np.r_[0, np.cumsum(groups[:-1])]
    labels = valid['target'].to_numpy()
    active = np.zeros(len(groups), dtype=bool)
    contacts = np.zeros(len(groups), dtype=bool)
    varying_active = np.zeros(len(groups), dtype=bool)
    varying_contacts = np.zeros(len(groups), dtype=bool)
    for group, (start, size) in enumerate(zip(starts, groups)):
        group_labels = labels[start:start + size]
        active[group] = np.any(group_labels > 0)
        contacts[group] = np.any(group_labels == 3)
        local = values[start:start + size]
        local = local[np.isfinite(local)]
        varies = len(local) > 1 and np.any(local != local[0])
        varying_active[group] = varies and active[group]
        varying_contacts[group] = varies and contacts[group]
    return {
        'rows': int(len(values)), 'finite_rows': int(finite.sum()),
        'finite_share': float(finite.mean()) if len(values) else 0.0,
        'varying_active_searches': int(varying_active.sum()),
        'varying_contact_searches': int(varying_contacts.sum()),
        'active_searches': int(active.sum()), 'contact_searches': int(contacts.sum()),
        'searches': int(len(groups)),
    }


def top10_movement(valid, first_score, second_score):
    groups, starts, _, _, _ = group_data(valid)
    item_ids = valid['item_id'].to_numpy()
    turnover = np.zeros(len(groups), dtype=np.float64)
    for index, (start, size) in enumerate(zip(starts, groups)):
        stop = start + size
        first = np.lexsort((item_ids[start:stop], -first_score[start:stop]))[:min(10, size)]
        second = np.lexsort((item_ids[start:stop], -second_score[start:stop]))[:min(10, size)]
        turnover[index] = 1 - len(set(first.tolist()) & set(second.tolist())) / max(1, min(10, size))
    return float(turnover.mean()) if len(turnover) else None


def summarize(records, paired):
    regular = [record['metrics'] for record in records if record['gap'] == 0]
    gap_metrics = next(record['metrics'] for record in records if record['gap'] == 3)
    means = {
        metric: float(np.mean([day[VARIANT][metric] for day in regular]))
        for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')
    }
    gates = {
        GATE: means['ndcg'] > value if GATE == 'mean_ndcg_above_34'
        else (means['contact_ndcg'] >= value if GATE == 'contact_ndcg_at_least_34'
              else gap_metrics[VARIANT]['ndcg'] >= value)
        for GATE, value in GATES.items()
    }
    legacy = {
        GATE: means['ndcg'] > value if GATE == 'mean_ndcg_above_26'
        else (means['contact_ndcg'] >= value if GATE == 'contact_ndcg_at_least_20b'
              else gap_metrics[VARIANT]['ndcg'] >= value)
        for GATE, value in LEGACY_GATES.items()
    }
    pooled_final = np.zeros(1000)
    pooled_contact = np.zeros(1000)
    pooled_branch = np.zeros(1000)
    regular_splits = [(day, gap) for day, gap in SPLITS if gap == 0]
    for split in regular_splits:
        for target, key in ((pooled_final, 'final_vs_34'),
                            (pooled_contact, 'final_vs_34_contact'),
                            (pooled_branch, 'branch_b_minus_34')):
            delta = paired[split][key]
            rng = np.random.default_rng(42 + split[0])
            indices = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
            target += delta[indices].mean(axis=1) / len(regular_splits)
    return {
        'mean_days_2_4': means,
        'gap_day_4': gap_metrics[VARIANT],
        'paired_ci95_final_vs_34_regular': np.quantile(pooled_final, [.025, .975]).tolist(),
        'paired_ci95_final_vs_34_contact_regular': np.quantile(pooled_contact, [.025, .975]).tolist(),
        'paired_ci95_branch_b_minus_34_regular': np.quantile(pooled_branch, [.025, .975]).tolist(),
        'gates_vs_34': gates, 'accepted_vs_34': all(gates.values()),
        'legacy_gates_vs_26_20b': legacy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('DS Bootcamp Classic ML + LLM 27w1'))
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--controls', type=Path, default=BASELINE_DIR)
    parser.add_argument('--output', type=Path, default=RUN_DIR)
    args = parser.parse_args()
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from controls and previous predictions')
    args.output.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    log = (args.output / 'train.log').open('a')
    sys.stdout = Tee(sys.__stdout__, log)
    print(f'Run #36 with archived #34 A: data={args.data}, output={args.output}', flush=True)
    print('B adds only similar-item contact rate after the frozen #34 features.', flush=True)
    source, feature_diagnostics = prepare_source(args.data, args.output)
    if (feature_diagnostics['mapping_pairs'] != 248335
            or feature_diagnostics['eligible_groups'] != 13575):
        raise ValueError(f'Contact group map preflight mismatch: {feature_diagnostics}')
    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], V06),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        '26-lexical-recency-blend': ('26_blend',),
        '27-position-match': ('27_position_match',),
        '34-peer-title-similarity': (SCORE_A,),
    })
    records, paired = [], {}
    model_times = []
    metrics_path = args.output / 'metrics.jsonl'
    with metrics_path.open('w') as metrics_log:
        for model_number, (day, gap) in enumerate(SPLITS, start=1):
            print(f'Evaluating day {day}, gap {gap}', flush=True)
            name = f'validation-day-{day}-gap-{gap}.parquet'
            checkpoint = args.output / name
            previous = pl.read_parquet(args.previous / name)
            controls = pl.read_parquet(args.controls / name)
            require_alignment(controls, previous)
            _, train, valid, contact_diagnostics = split_frames(source, day, gap)
            require_alignment(valid, previous)
            c34, score34 = archived_a(controls, day, gap)
            contact_values = valid[FEATURE].to_numpy().astype(np.float32, copy=False)
            expected_finite = EXPECTED_VALID_FINITE[day, gap]
            if int(np.isfinite(contact_values).sum()) != expected_finite:
                raise ValueError(
                    f'Contact feature coverage mismatch day{day}/gap{gap}: '
                    f'{int(np.isfinite(contact_values).sum())} != {expected_finite}'
                )
            oracle_path = Path(f'/private/tmp/avito-36-feature-day{day}-gap{gap}-sol.npy')
            if oracle_path.exists():
                oracle = np.load(oracle_path)
                if oracle.shape != contact_values.shape or not np.array_equal(
                        oracle.astype(np.float32, copy=False), contact_values, equal_nan=True):
                    raise ValueError(f'Independent contact feature oracle mismatch day{day}/gap{gap}')
            coverage = feature_coverage(valid, contact_values)
            if coverage['varying_contact_searches'] != EXPECTED_VARYING_CONTACTS[day, gap]:
                raise ValueError(f'Varying contact-search count mismatch day{day}/gap{gap}: {coverage}')
            if (day, gap) == (2, 0) and coverage['varying_active_searches'] != 5703:
                raise ValueError(f'Varying active-search count mismatch: {coverage}')
            live_peer = valid[PEER].to_numpy().astype(np.float32, copy=False)
            archived_peer = controls[PEER].to_numpy().astype(np.float32, copy=False)
            if not np.array_equal(live_peer, archived_peer, equal_nan=True):
                raise ValueError(f'Live peer feature differs from archived #34 day{day}/gap{gap}')
            if gap == 3 and np.isfinite(train[FEATURE].to_numpy()).any():
                raise ValueError('Day-4 gap-3 training feature must be entirely NaN')
            if checkpoint.exists():
                predictions = pl.read_parquet(checkpoint)
                require_alignment(predictions, previous)
                if not predictions.select(controls.columns).equals(controls):
                    raise ValueError(f'Checkpoint controls differ for day {day}, gap {gap}')
                saved = predictions[FEATURE].to_numpy().astype(np.float32, copy=False)
                if not np.array_equal(saved, contact_values, equal_nan=True):
                    raise ValueError(f'Checkpoint contact feature differs for day {day}, gap {gap}')
            else:
                a_train = select_features(train.drop(FEATURE, PEER, GROUP_TOKEN), '23_lexical').hstack(
                    train.select(PEER)
                )
                a_valid = select_features(valid.drop(FEATURE, PEER, GROUP_TOKEN), '23_lexical').hstack(
                    valid.select(PEER)
                )
                b_train = a_train.hstack(train.select(FEATURE))
                b_valid = a_valid.hstack(valid.select(FEATURE))
                c35, elapsed = catboost_rank(
                    b_train, b_valid, fold_name=f'day{day}-gap{gap}',
                    model_number=model_number, prior_seconds=model_times,
                )
                model_times.append(elapsed)
                v06 = controls[V06].to_numpy()
                v20 = controls[V20].to_numpy()
                score35 = .5 * v20 + .5 * (.75 * c35 + .25 * v06)
                algebraic = score34 + .375 * (c35 - c34)
                if not np.allclose(score35, algebraic, rtol=0, atol=1e-14):
                    raise ValueError('Direct and algebraic #34 blend formulas disagree')
                predictions = controls.with_columns(
                    pl.Series(CAT_B, c35), pl.Series(BRANCH_B, .75 * c35 + .25 * v06),
                    pl.Series(FEATURE, contact_values), pl.Series(VARIANT, score35),
                )
                temp = checkpoint.with_suffix('.parquet.tmp')
                predictions.write_parquet(temp)
                temp.replace(checkpoint)

            c35_saved = predictions[CAT_B].to_numpy()
            branch35_saved = predictions[BRANCH_B].to_numpy()
            score35_saved = predictions[VARIANT].to_numpy()
            direct_branch = .75 * c35_saved + .25 * controls[V06].to_numpy()
            direct_final = .5 * controls[V20].to_numpy() + .5 * direct_branch
            algebraic_final = controls[SCORE_A].to_numpy() + .375 * (
                c35_saved - controls[CAT_A].to_numpy()
            )
            if (not np.allclose(branch35_saved, direct_branch, rtol=0, atol=1e-14)
                    or not np.allclose(score35_saved, direct_final, rtol=0, atol=1e-14)
                    or not np.allclose(score35_saved, algebraic_final, rtol=0, atol=1e-14)):
                raise ValueError('Saved B checkpoint disagrees with direct #34 blend arithmetic')
            expected = expected_by_split[day, gap]
            record, _ = evaluate(
                predictions, expected, day, gap, candidate=VARIANT, parents=None,
            )
            c35 = predictions[CAT_B].to_numpy()
            score35 = predictions[VARIANT].to_numpy()
            branch_delta = paired_delta(valid, c35, c34)
            final_delta = paired_delta(valid, score35, score34)
            contact_delta = paired_delta(valid, score35, score34, contacts=True)
            record.update({
                'paired_branch_b_minus_34': {
                    'mean_ndcg_delta': float(branch_delta.mean()),
                    'ci95': paired_ci(branch_delta), 'active_searches': int(len(branch_delta)),
                },
                'paired_final_vs_34': {
                    'mean_ndcg_delta': float(final_delta.mean()),
                    'ci95': paired_ci(final_delta), 'active_searches': int(len(final_delta)),
                },
                'paired_contact_final_vs_34': {
                    'mean_contact_ndcg_delta': float(contact_delta.mean()),
                    'ci95': paired_ci(contact_delta), 'contact_searches': int(len(contact_delta)),
                },
                'similar_item_contact_rate_coverage': coverage,
                'contact_rate_support': contact_diagnostics,
                'gap3_catboost_exact_tie': bool(gap == 3 and np.array_equal(c35, c34)),
                'top10_turnover_vs_34': top10_movement(valid, score34, score35),
            })
            records.append(record)
            paired[day, gap] = {
                'branch_b_minus_34': branch_delta,
                'final_vs_34': final_delta,
                'final_vs_34_contact': contact_delta,
            }
            line = json.dumps(record)
            metrics_log.write(line + '\n')
            metrics_log.flush()
            print(line, flush=True)

    summary = summarize(records, paired)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    sys.stdout = original_stdout
    log.close()


if __name__ == '__main__':
    main()
