# Эксперимент 40: cross-token признаки запроса и заголовка

## Гипотеза и протокол

К sparse pairwise query/title ranker #37 добавляется отдельный блок взаимодействий между токенами запроса и заголовка. Для каждого объявления создаются бинарные признаки `qx_t:{query_token}|{title_token}` для всех уникальных пар `q != t`; комбинации не ограничиваются. Блок хешируется отдельно через `FeatureHasher(n_features=2^18, input_type='dict', alternate_sign=False, dtype=float32)` и добавляется справа от исходных #37 признаков.

Сравнение фиксирует выборку: на каждом из четырёх временных срезов повторно обучен контроль U штатным кодом #37 на тех же парах, с исходным порядком и фильтром нулевых base-разностей. До обучения H margin и итоговый score U проверены побитово против архивного #37 на всех срезах. Кандидат H получает только эти сохранённые пары и добавленный cross-блок; пары, отсеянные базовым фильтром, обратно не добавляются. Обе ветви используют одинаковые параметры SGD и score `#34 + 0.10 * z_margin`.

Sol независимо проверил sampled/kept indices, labels и CSR-хеши base, cross и augmented matrices до fit. После fit независимый audit побитово сверил U с #37 и пересчитал scores, метрики, paired intervals, coverage, turnover и gates.

Пороги относительно архивного #37: средний NDCG дней 2–4 строго выше `0.3021523853641255`, Contact NDCG не ниже `0.3750023526811967`, NDCG дня 4 / gap 3 не ниже `0.29708671145690374`.

## Результаты

| Вариант | Средний NDCG, дни 2–4 | Средний Contact NDCG | NDCG, день 4 / gap 3 |
| --- | ---: | ---: | ---: |
| Архивный #37 | 0.30215239 | 0.37500235 | 0.29708671 |
| Повторный контроль U | 0.30215239 | 0.37500235 | 0.29708671 |
| Cross-вариант H | 0.30237120 | 0.37496552 | 0.29765458 |

Побитовый replay U совпал с #37 на всех четырёх срезах. H прошёл пороги среднего NDCG и gap‑3 NDCG, но Contact NDCG оказался ниже порога на `0.00003683`. По заранее заданному правилу H не принят; сохраняется #37.

Основное matched-сравнение H−U по регулярным дням: NDCG `+0.00021881`, pooled paired 95% CI `[−0.00055528, +0.00097944]`; Contact NDCG `−0.00003683`, CI `[−0.00283954, +0.00300626]`. Интервалы включают ноль.

| Срез | Δ NDCG H−U | Margin coverage U / H |
| --- | ---: | ---: |
| День 2 / gap 0 | +0.00058757 | 18 195 / 18 194 выдач |
| День 3 / gap 0 | +0.00020820 | 18 146 / 18 146 выдач |
| День 4 / gap 0 | −0.00013934 | 18 934 / 18 934 выдач |
| День 4 / gap 3 | +0.00056787 | 18 933 / 18 935 выдач |

Cross-блок содержит 3 998 514 / 5 863 872 / 7 645 112 / 1 959 316 ненулевых ячеек в четырёх срезах; augmented matrices — 5 550 504 / 8 130 334 / 10 605 686 / 2 730 662. Полный train/test inference и Stepik-пакет подготовлены отдельно; см. [отчёт full test](full-test/FULL-TEST-REPORT.md). Актуальные внешние оценки собраны в реестре отправок.

## Артефакты и воспроизведение

- `oracle.json`, `preflight.json` — frozen независимые fingerprint-ы и проверенные preflight counts.
- `train.log`, `metrics.jsonl`, `summary.json`, `diagnostics.json` — прогресс, метрики, интервалы, gates, параметры и audits.
- `validation-day-*-gap-*.parquet` — ключи/метки, архивный #37, битово идентичный U, H margins и scores.
- `ranking/pairwise_query_title_cross.py`, `ranking/pairwise_query_title_cross_experiment.py`, `tests/test_pairwise_query_title_cross.py` — helper, runner и fixture.
- `full-test/` — full-train score и готовый Stepik-пакет для #40.

Fixture:

```bash
python -B -m tests.test_pairwise_query_title_cross
```

Сначала выполнить независимый preflight, затем fit:

```bash
python -B -m ranking.pairwise_query_title_cross_experiment \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/40-query-title-cross-interactions
python -B -m ranking.pairwise_query_title_cross_experiment \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/40-query-title-cross-interactions \
  --fit
```
