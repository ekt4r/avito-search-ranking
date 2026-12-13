"""Generate a test submission for a validated hypothesis from experiments 10–15."""
import argparse
from pathlib import Path

from ranking.ranking_followups import (
    KEYS, SHUFFLE_SEEDS, as_of, attach_word_history, build_train, catboost_scores,
    load, np, pl, prepare, selectors, semantic_features, title_corpus, word_frames, word_matches,
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--semantic-cache', type=Path, required=True)
    parser.add_argument('--test-semantic-cache', type=Path, required=True)
    parser.add_argument('--v06', type=Path, required=True)
    parser.add_argument('--v08', type=Path, required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--segment', default='')
    args = parser.parse_args()
    base = pl.read_csv(args.v08).with_row_index('original_order').sort(KEYS)
    v06 = pl.read_csv(args.v06).sort(KEYS)
    raw = load(args.data / 'train.csv.gz')
    raw_test = load(args.data / 'test.csv.gz')
    if not base.select(KEYS).equals(v06.select(KEYS)) or not base.select(KEYS).equals(raw_test.select(KEYS)):
        raise ValueError('Test candidate keys differ')
    control, companion = base['score'].to_numpy(), v06['score'].to_numpy()
    corpus = title_corpus(raw)
    numeric, test = prepare(raw, corpus), prepare(raw_test, corpus)
    cutoff = int(numeric['day'].max()) + 1
    candidate = args.candidate
    if candidate == '10_gate':
        numeric = numeric.hstack(semantic_features(raw, args.semantic_cache, 'cpu'))
        test = test.hstack(semantic_features(raw_test, args.test_semantic_cache, 'cpu'))
    if candidate == '15_word_history':
        _, stats, numeric = word_frames(raw, numeric)
        test = attach_word_history(test.with_columns(word_matches(raw_test)), stats, cutoff)
    del raw, raw_test
    past, train = build_train(numeric, cutoff)
    valid = as_of(test, past)
    if candidate == '10_gate':
        groups, segments = selectors(valid)
        vote = .75 * catboost_scores(train, valid)[160] + .25 * companion
        score = np.where(np.repeat(segments['weak_overlap'], groups), vote, control)
    elif candidate.startswith('11_'):
        seeds = SHUFFLE_SEEDS if candidate == '11_average' else (int(candidate.split('_')[-1]),)
        votes = [catboost_scores(train, valid, shuffle=seed)[160] for seed in seeds]
        score = .75 * np.mean(votes, axis=0) + .25 * companion
    elif candidate.startswith('12_'):
        iterations = int(candidate.split('_')[1])
        depth = 8 if candidate.endswith('_depth8') else 6
        score = .75 * catboost_scores(train, valid, iterations=(iterations,), depth=depth)[iterations] + .25 * companion
    elif candidate == '13_contact':
        score = .9 * control + .1 * catboost_scores(train, valid, objective='PairLogit')[160]
    elif candidate == '14_segment_fallback':
        groups, segments = selectors(valid)
        gate = segments.get(args.segment, np.zeros(len(groups), dtype=bool))
        score = np.where(np.repeat(gate, groups), companion, control)
    elif candidate == '15_word_history':
        score = .75 * catboost_scores(train, valid)[160] + .25 * companion
    else:
        raise ValueError(f'Unknown candidate: {candidate}')
    if not np.isfinite(score).all():
        raise ValueError('Non-finite test score')
    with args.output.open('xb') as out:
        base.with_columns(pl.Series('score', score)).sort('original_order').select(KEYS + ['score']).write_csv(out)

if __name__ == '__main__':
    main()
