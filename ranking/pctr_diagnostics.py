"""Measure paired differences in per-query NDCG and contact placement."""
import argparse
import json
from pathlib import Path

from ranking.pctr_blend import np, pl, scores_by_query, sizes

def placements(frame, weight):
    groups = sizes(frame)
    y = frame['target'].to_numpy()
    scores = scores_by_query(frame, weight)
    starts = np.r_[0, np.cumsum(groups[:-1])]
    group = np.repeat(np.arange(len(groups)), groups)
    position = np.arange(len(y)) - np.repeat(starts, groups)
    rank_order = np.lexsort((-scores, group))
    ideal_order = np.lexsort((-y, group))
    discounts = np.where(position < 10, 1 / np.log2(position + 2), 0)
    dcg = np.add.reduceat(discounts * y[rank_order], starts)
    ideal = np.add.reduceat(discounts * y[ideal_order], starts)
    active = ideal > 0
    ndcg = np.divide(dcg, ideal, out=np.zeros_like(dcg), where=active)
    best_contact = np.minimum.reduceat(np.where(y[rank_order] == 3, position + 1, np.inf), starts)
    return ndcg, active, best_contact

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--weight', type=float, required=True)
    args = parser.parse_args()
    output = []
    for path in sorted(args.directory.glob('validation-day-*.parquet')):
        frame = pl.read_parquet(path)
        baseline, active, base_contact = placements(frame, 0)
        candidate, _, candidate_contact = placements(frame, args.weight)
        pctr, _, pctr_contact = placements(frame, 1)
        contact = np.isfinite(base_contact)
        output.append({
            'split': path.stem,
            'active_queries': int(active.sum()),
            'candidate_wins': int(((candidate - baseline) > 1e-12).sum()),
            'candidate_losses': int(((baseline - candidate) > 1e-12).sum()),
            'pctr_beats_ensemble': int(((pctr - baseline) > 1e-12).sum()),
            'contact_queries': int(contact.sum()),
            'contact_outside_top10': {
                'ensemble': int((base_contact[contact] > 10).sum()),
                'blend': int((candidate_contact[contact] > 10).sum()),
                'pctr': int((pctr_contact[contact] > 10).sum()),
            },
        })
    print(json.dumps(output, indent=2))

if __name__ == '__main__':
    main()
