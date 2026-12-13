"""Direct LightGBM regression targets derived from query IDCG@10."""
import numpy as np

from ranking.improvements import CATEGORICAL, PARAMS, arrays, lgb, sizes
from ranking.idcg_poisson import group_data

DISCOUNT = 1 / np.log2(np.arange(2, 12))


def direct_targets(labels, group_sizes, idcg=None):
    """Return active row mask, y, y/IDCG, equal-exposure weights, and IDCG."""
    labels = np.asarray(labels, dtype=np.float64)
    group_sizes = np.asarray(group_sizes, dtype=np.int64)
    starts = np.r_[0, np.cumsum(group_sizes[:-1])]
    if idcg is None:
        idcg = np.zeros(len(group_sizes), dtype=np.float64)
        for i, (start, size) in enumerate(zip(starts, group_sizes)):
            gains = np.sort(labels[start:start + size])[::-1][:10]
            idcg[i] = np.dot(gains, DISCOUNT[:len(gains)])
    else:
        idcg = np.asarray(idcg, dtype=np.float64)
        if len(idcg) != len(group_sizes):
            raise ValueError('IDCG values and group sizes differ')
    active_groups = idcg > 0
    active_rows = np.repeat(active_groups, group_sizes)
    repeated_idcg = np.repeat(idcg, group_sizes)
    raw_weights = np.repeat(1 / group_sizes, group_sizes)[active_rows]
    if len(raw_weights):
        raw_weights /= raw_weights.mean()
    return (
        active_rows,
        labels[active_rows],
        labels[active_rows] / repeated_idcg[active_rows],
        raw_weights,
        idcg,
    )


def predict(train, valid, rounds=68):
    """Fit the 30a and 30b LightGBM regressors and score every valid row."""
    x, names = arrays(train)
    vx, valid_names = arrays(valid)
    if names != valid_names:
        raise ValueError('Training and inference features differ')
    groups, _, labels, _, idcg = group_data(train)
    active_rows, target_a, target_b, weights, idcg = direct_targets(labels, groups, idcg)
    if not active_rows.any():
        raise ValueError('No active training search groups')
    scores = {}
    for name, target in (('30a_reg_y', target_a), ('30b_reg_y_over_idcg', target_b)):
        dataset = lgb.Dataset(
            x[active_rows], label=target, weight=weights, feature_name=names,
            categorical_feature=CATEGORICAL,
        )
        model = lgb.train(dict(PARAMS, objective='regression_l2'), dataset, num_boost_round=rounds)
        scores[name] = model.predict(vx, raw_score=True)
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError('Non-finite regression scores')
    return scores, idcg
