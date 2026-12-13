"""Evaluate sparse last-viewed candidate similarity as a fixed #34 rerank."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

from ranking.finalist_blend import CONTROLS, EXPERIMENTS, evaluate, read_controls, require_alignment
from ranking.idcg_poisson import group_data
from ranking.improvements import load
from ranking.pctr_blend import KEYS, SPLITS
from ranking.peer_title_similarity import day0_idf_corpus
from ranking.ranking_followups import score_metrics
from ranking.last_viewed_item_similarity import FEATURE, ELIGIBLE, feature_values

SCORE_A = '34_peer_title_similarity_blend'
VARIANT = '38_last_viewed_item_similarity_blend'
RUN_DIR = EXPERIMENTS / '38-last-viewed-item-similarity'
BASELINE_DIR = EXPERIMENTS / '34-peer-title-similarity'
PREVIOUS = EXPERIMENTS / '03-pctr-blend'
WEIGHT = 0.10
GATES = {
    'mean_ndcg_above_34': 0.3016471509280039,
    'contact_ndcg_at_least_34': 0.37300848391847,
    'gap_ndcg_at_least_34': 0.2969477598798886,
}
EXPECTED_ELIGIBLE = {0: 41918, 1: 48232, 2: 41411, 3: 37702, 4: 42264,
                     8: 15177, 9: 10252, 10: 9928, 11: 6364, 12: 4791}
EXPECTED_NONZERO = {0: 15619, 1: 18837, 2: 15486, 3: 14661, 4: 17728}


def paired_delta(valid, candidate, baseline, *, contacts=False):
    _, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    selected = np.maximum.reduceat(labels, starts) == 3 if contacts else active
    normalizer = np.where(active, ideal, 1.0)
    return (dcg(candidate) - dcg(baseline))[selected] / normalizer[selected]


def ci95(delta, seed=42):
    if not len(delta):
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
    return np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()


def turnover(valid, a, b):
    groups, starts, _, _, _ = group_data(valid)
    items = valid['item_id'].to_numpy()
    changed = np.zeros(len(groups), dtype=np.float64)
    for g, (start, size) in enumerate(zip(starts, groups)):
        stop = start + size
        ia = np.lexsort((items[start:stop], -a[start:stop]))[:min(10, size)]
        ib = np.lexsort((items[start:stop], -b[start:stop]))[:min(10, size)]
        changed[g] = 1 - len(set(ia.tolist()) & set(ib.tolist())) / max(1, min(10, size))
    return float(changed.mean()) if len(changed) else None


def summarize(records, paired):
    regular = [r['metrics'] for r in records if r['gap'] == 0]
    gap = next(r['metrics'] for r in records if r['gap'] == 3)
    means = {name: {metric: float(np.mean([m[name][metric] for m in regular]))
                    for metric in ('ndcg', 'contact_ndcg', 'contact_hit10')}
             for name in (SCORE_A, VARIANT)}
    p_ndcg = np.zeros(1000)
    p_contact = np.zeros(1000)
    splits = [(d, g) for d, g in SPLITS if g == 0]
    for day, gap0 in splits:
        for key, accum in (('ndcg', p_ndcg), ('contact', p_contact)):
            delta = paired[day, gap0][key]
            rng = np.random.default_rng(42 + day)
            ix = rng.integers(len(delta), size=(1000, len(delta)), dtype=np.int32)
            accum += delta[ix].mean(axis=1) / len(splits)
    gates = {
        'mean_ndcg_above_34': means[VARIANT]['ndcg'] > GATES['mean_ndcg_above_34'],
        'contact_ndcg_at_least_34': means[VARIANT]['contact_ndcg'] >= GATES['contact_ndcg_at_least_34'],
        'gap_ndcg_at_least_34': gap[VARIANT]['ndcg'] >= GATES['gap_ndcg_at_least_34'],
    }
    return {
        'mean_days_2_4': means, 'gap_day_4': gap,
        'paired_ci95_final_vs_34_regular': np.quantile(p_ndcg, [.025, .975]).tolist(),
        'paired_ci95_contact_vs_34_regular': np.quantile(p_contact, [.025, .975]).tolist(),
        'gates_vs_34': gates, 'accepted_vs_34': all(gates.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('DS Bootcamp Classic ML + LLM 27w1'))
    parser.add_argument('--controls', type=Path, default=BASELINE_DIR)
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--output', type=Path, default=RUN_DIR)
    args = parser.parse_args()
    if args.output.resolve() in (args.controls.resolve(), args.previous.resolve()):
        parser.error('Output directory must differ from controls and previous predictions')
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'Run #38: {args.data} -> {args.output}', flush=True)

    raw = load(args.data / 'train.csv.gz')
    day0 = raw.filter(pl.col('day') == 0)
    corpus = day0_idf_corpus(day0)
    if corpus['n'] != 63305 or len(corpus['df']) != 40825:
        raise ValueError(f'Unexpected day0 IDF corpus: N={corpus["n"]}, vocab={len(corpus["df"])}')

    # Compute once per day; require exact independent-oracle row counts before evaluation.
    day_features = {}
    feature_diagnostics = {}
    test_raw = None
    for day, expected_count in EXPECTED_ELIGIBLE.items():
        if day <= 4:
            rows = raw.filter(pl.col('day') == day).sort(KEYS)
        else:
            if test_raw is None:
                test_raw = load(args.data / 'test.csv.gz')
            rows = test_raw.filter(pl.col('day') == day).sort(KEYS)
        vals, eligible = feature_values(rows, corpus)
        got = int(eligible.sum())
        if got != expected_count:
            raise ValueError(f'Independent feature oracle mismatch day{day}: eligible={got}, expected={expected_count}')
        if day <= 4 and int(np.count_nonzero(vals)) != EXPECTED_NONZERO[day]:
            raise ValueError(f'Independent feature oracle mismatch day{day}: nonzero={np.count_nonzero(vals)}')
        day_features[day] = (rows, vals, eligible)
        feature_diagnostics[str(day)] = {
            'rows': rows.height, 'eligible_rows': got,
            'nonzero_rows': int(np.count_nonzero(vals)),
            'eligible_searches': int(np.maximum.reduceat(eligible, np.r_[0, np.flatnonzero(rows["search_id"].to_numpy()[1:] != rows["search_id"].to_numpy()[:-1]) + 1]).sum()),
        }
        print(f'Feature oracle day={day}: eligible={got} nonzero={np.count_nonzero(vals)}', flush=True)

    test_rows_4 = day_features[4][0]
    test_vals_4 = day_features[4][1]
    parity_values, parity_eligible = feature_values(test_rows_4, corpus)
    # Explicit duplicate computation protects the paired gap-0/gap-3 day-4 contract.
    if not np.array_equal(test_vals_4, parity_values) or not np.array_equal(
        day_features[4][2], parity_eligible,
    ):
        raise ValueError('Day-4 gap0/gap3 feature vectors differ')

    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], 'v06'),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        '26-lexical-recency-blend': ('26_blend',),
        '27-position-match': ('27_position_match',),
        '34-peer-title-similarity': (SCORE_A,),
    })
    records, paired = [], {}
    with (args.output / 'metrics.jsonl').open('w') as metrics_log:
        for day, gap in SPLITS:
            previous = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            controls = pl.read_parquet(args.controls / f'validation-day-{day}-gap-{gap}.parquet')
            require_alignment(controls, previous)
            rows, values, eligible = day_features[day]
            require_alignment(rows, previous)
            archived = controls[SCORE_A].to_numpy().astype(np.float64, copy=False)
            direct = .5 * controls['20_recency'].to_numpy() + .5 * (
                .75 * controls['catboost_34'].to_numpy() + .25 * controls['v06'].to_numpy()
            )
            if not np.array_equal(archived, direct):
                raise ValueError(f'Archived #34 blend replay mismatch day{day}/gap{gap}')
            candidate = archived + WEIGHT * values
            predictions = controls.with_columns(
                pl.Series(FEATURE, values, dtype=pl.Float32),
                pl.Series(ELIGIBLE, eligible), pl.Series(VARIANT, candidate),
            )
            scores = {name: controls[name].to_numpy() for name in (
                'v08', '11_average', '15_word_history', 'v06', '20_recency',
                '23_lexical', '26_blend', '27_position_match', SCORE_A,
            )}
            scores[VARIANT] = candidate
            metrics, _ = score_metrics(predictions, scores, {}, reference=SCORE_A)
            for name, value in expected_by_split[day, gap].items():
                if not np.isclose(metrics[name]['ndcg'], value, atol=1e-8, rtol=0):
                    raise ValueError(f'Control metric mismatch {name} day{day}/gap{gap}')
            delta = paired_delta(rows, candidate, archived)
            contact_delta = paired_delta(rows, candidate, archived, contacts=True)
            record = {
                'day': day, 'gap': gap, 'metrics': metrics,
                'eligible': int(eligible.sum()), 'nonzero': int(np.count_nonzero(values)),
                'eligible_searches': feature_diagnostics[str(day)]['eligible_searches'],
                'varying_searches': int(np.count_nonzero([
                    np.ptp(values[a:b]) > 0 for a, b in zip(
                        np.r_[0, np.flatnonzero(rows['search_id'].to_numpy()[1:] != rows['search_id'].to_numpy()[:-1]) + 1],
                        np.r_[np.flatnonzero(rows['search_id'].to_numpy()[1:] != rows['search_id'].to_numpy()[:-1]) + 1, rows.height])
                ])),
                'paired_final_vs_34': {'mean_delta': float(delta.mean()), 'ci95': ci95(delta)},
                'paired_contact_vs_34': {'mean_delta': float(contact_delta.mean()), 'ci95': ci95(contact_delta)},
                'top10_turnover_vs_34_all_searches': turnover(rows, archived, candidate),
            }
            paired[day, gap] = {'ndcg': delta, 'contact': contact_delta}
            records.append(record)
            predictions.write_parquet(args.output / f'validation-day-{day}-gap-{gap}.parquet')
            metrics_log.write(json.dumps(record) + '\n')
            metrics_log.flush()
            print(json.dumps(record), flush=True)

    summary = summarize(records, paired)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'diagnostics.json').write_text(json.dumps({
        'frozen_day0_idf': {'documents': corpus['n'], 'vocabulary': len(corpus['df'])},
        'mix_weight': WEIGHT, 'feature_definition': 'weighted Jaccard of residual titles against unique most-recent-viewed candidate within search',
        'hours_cast': 'Float64 strict=False; finite and >=0', 'test_history_frozen': True,
        'day_features': feature_diagnostics,
        'gates_vs_34': summary['gates_vs_34'], 'accepted_vs_34': summary['accepted_vs_34'],
    }, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
