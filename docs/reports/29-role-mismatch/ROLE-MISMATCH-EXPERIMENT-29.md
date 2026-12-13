# Experiment 29: accessory/product role mismatch

## Hypothesis

Flag a candidate when its title begins with a fixed accessory token, the query
contains no accessory token, and a meaningful token appears in both the query
and the title after that first accessory token. The feature is lexical and
one-sided; it does not claim to determine product semantics generally.

The frozen vocabulary is `чехол`, `чехлы`, `ремешок`, `ремешки`, `кабель`,
`кабели`, `адаптер`, `адаптеры`, `зарядка`, `зарядки`, `запчасть`, and
`запчасти`. Tokens use lowercase text, normalize `ё` to `е`, and match
`[a-zа-я0-9]+`. Shared tokens must be at least two characters, contain a
letter, and not be one of `для`, `на`, `по`, `от`, `из`, `под`, `без`, `или`,
`при`, `над`, `как`. The marker only applies at the title's first token.

## Evaluation

Added one `uint8` feature to version 08. The v06 companion remained fixed at
25% and CatBoost at 75%. Training settings, seeds, and the four temporal splits
were unchanged. Keys and labels were checked against the cached controls, and
the computed v06 prediction matched experiment 27 exactly on every split.

## Results

| Metric | Experiment 29 | Reference | Difference |
| --- | ---: | ---: | ---: |
| Mean NDCG, days 2–4 | 0.29989248 | v08 0.30045431 | -0.00056183 |
| Mean NDCG, days 2–4 | 0.29989248 | 26 0.30154825 | -0.00165577 |
| Mean NDCG, days 2–4 | 0.29989248 | 15 0.30127318 | -0.00138070 |
| Mean Contact NDCG, days 2–4 | 0.36872174 | 20b gate 0.37211938 | -0.00339765 |
| Day 4 NDCG, gap 3 | 0.29746757 | v08 0.29452343 | +0.00294413 |
| Day 4 NDCG, gap 3 | 0.29746757 | 26 0.29595727 | +0.00151029 |

The candidate passes the gap NDCG criterion, but fails the mean NDCG and
Contact NDCG criteria. Its paired 95% bootstrap interval against v15 is
[-0.00277338, 0.00002963]. The feature marked 0.17–0.25% of validation rows;
about 2.9–3.2% of searches had a marked row. No local test CSV/TXT was exported
because all gates must pass; no external submission was made.

Per-split coverage includes varying search counts, active and contact counts,
and NDCG on active varying searches in `metrics.jsonl`.

## Reproduction

```bash
python -B -m tests.test_role_mismatch
python -B -m ranking.role_mismatch_experiment \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/29-role-mismatch
```

The output directory contains `metrics.jsonl`, `summary.json`, `train.log`,
and one predictions Parquet per split.
