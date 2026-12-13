# Experiment 28: search-local query IDF overlap

## Hypothesis

Within each `search_id`, weight each unique query token by
`log((1 + n) / (1 + df))`, where `n` is the number of candidate titles and
`df` counts candidate titles containing that token. The added feature is the
sum of weights for query tokens present in a candidate title, divided by the
sum of weights for all unique query tokens. Empty or zero-weight queries score
zero. No labels or history enter this calculation.

## Evaluation

Added the feature to the version 08 CatBoost feature set. The shared v06 score
was kept at the same 25% blend weight; CatBoost contributes 75%. Training,
splits, CatBoost settings and seeds were unchanged. The four saved splits are
days 2, 3 and 4 with gap 0, plus day 4 with gap 3. Keys, labels, v08 controls,
v06 controls and the cached experiment 27 predictions were checked against the
existing Parquet files. The computed v06 score matched experiment 27 exactly.

## Results

| Metric | Experiment 28 | Acceptance threshold | Result |
| --- | ---: | ---: | --- |
| Mean NDCG, days 2–4 | 0.30029412 | > 0.30154825 (experiment 26) | Fail |
| Mean Contact NDCG, days 2–4 | 0.37017441 | >= 0.37211938 (20b) | Fail |
| Day 4 NDCG, gap 3 | 0.29535676 | >= 0.29600294 (20b) | Fail |

Mean NDCG was 0.30045431 for v08 and 0.30154825 for experiment 26. The paired
95% bootstrap interval for the candidate's NDCG delta against v15 was
[-0.00234349, 0.00047841]. The hypothesis did not pass the pre-agreed gates;
no local test predictions were exported and no external submission was made.

## Reproduction

```bash
python -B -m tests.test_match_idf
python -B -m ranking.query_idf \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/28-query-idf
```

The output directory contains `metrics.jsonl`, `summary.json`, and one
prediction Parquet per split. `train.log` records run stages and headline
results; the full per-split metrics are in `metrics.jsonl`.
