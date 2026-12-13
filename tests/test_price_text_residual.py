"""Small deterministic fixture for the cross-fitted #35 price feature."""
import numpy as np
import polars as pl

from ranking.price_text_residual import FEATURE, N_FOLDS, fold_for_item, price_residuals


def fixture():
    rows = []
    # This invalid lex-first row must not hide the later eligible canonical row.
    rows.append({
        'search_id': '000-invalid', 'item_id': 'item_0', 'day': 0,
        'title': '', 'category': 1, 'price': 900.0,
    })
    for i in range(60):
        rows.append({
            'search_id': f'{i + 1:03d}-day0', 'item_id': f'item_{i}', 'day': 0,
            'title': f'пылесос модель {i % 7} товар {i}',
            'category': i % 4, 'price': float(1000 + i * 17),
        })
    rows.extend([
        {'search_id': '900-day1-repeat', 'item_id': 'item_0', 'day': 1,
         'title': 'пылесос модель 0 товар 0', 'category': 0, 'price': 777.0},
        {'search_id': '901-bad-price', 'item_id': 'item_bad_price', 'day': 1,
         'title': 'чайник хороший', 'category': 1, 'price': 0.0},
        {'search_id': '902-hidden-only', 'item_id': 'item_hidden', 'day': 1,
         'title': '[скрыто]', 'category': 1, 'price': 500.0},
    ])
    return pl.DataFrame(rows).sort(['search_id', 'item_id'])


def main():
    raw = fixture()
    feature, diag = price_residuals(raw, log=lambda _: None)
    values = feature.to_numpy()
    assert feature.name == FEATURE and feature.dtype == pl.Float32
    assert len(values) == raw.height
    assert diag['eligible_day0_items'] == 60
    assert sum(row['heldout_items'] for row in diag['folds']) == 60
    assert all(row['train_items'] + row['heldout_items'] == 60 for row in diag['folds'])
    assert all(row['heldout_items'] > 0 for row in diag['folds'])
    assert np.isfinite(diag['day0_oof_mae_log_price'])
    assert np.isfinite(diag['day0_median_baseline_mae_log_price'])
    assert fold_for_item('item_0') == fold_for_item('item_0')
    by_id = dict(zip(raw['item_id'].to_list(), values))
    assert np.isnan(values[raw['search_id'].to_list().index('000-invalid')])
    assert np.isfinite(values[raw['search_id'].to_list().index('900-day1-repeat')])
    assert np.isnan(values[raw['search_id'].to_list().index('901-bad-price')])
    assert np.isnan(values[raw['search_id'].to_list().index('902-hidden-only')])
    print({'rows': raw.height, 'diagnostics': diag})


if __name__ == '__main__':
    main()
