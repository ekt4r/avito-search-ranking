# Experiment 32: Russian stemming coverage

## Hypothesis and control

The single new `float32` feature measures the fraction of unique, Cyrillic query tokens (length at least three) that do not match a title token exactly but do match one of its Russian Snowball stems. Tokens are lowercased with `ё` normalized to `е`; Latin, mixed, and numeric tokens are excluded. Exact matches contribute zero, the denominator includes every eligible unique query token, and empty queries produce zero. The feature uses only the current query/title row and NLTK 3.9.2's local `RussianStemmer`; it uses no labels or corpus fit.

The candidate reruns CatBoost v08 with this one feature and the same frozen 25% v06 companion. All four rolling-history splits and the original v08 controls were retained. Existing text-frequency features share the historical all-title, unlabeled corpus protocol.

## Results

| Model | Mean NDCG, days 2–4 | Mean Contact NDCG | Day 4 gap-3 NDCG |
| --- | ---: | ---: | ---: |
| #26 blend | 0.30154825 | 0.37211938 | 0.29595727 |
| v08 | 0.30045431 | 0.37125702 | 0.29452343 |
| 32 stem extra coverage | 0.29950884 | 0.36909047 | 0.29667609 |

The paired mean NDCG change versus v08 across days 2–4 was −0.00094548 (95% search-bootstrap interval [−0.00229478, +0.00049123]). The feature was nonzero in 9.6–10.9% of rows and varied within 51.6–53.7% of searches. The gap-3 NDCG gate passed by 0.00067316, but mean NDCG missed #26 by 0.00203941 and mean Contact NDCG missed 20b by 0.00302892. The candidate was rejected; no test export or external submission was made.

Per-split metrics, coverage diagnostics, and controls are in `metrics.jsonl`, `summary.json`, and the four validation Parquet files. Independent checks reproduced the candidate metrics and feature coverage.

## Reproduction

```bash
python -B -m tests.test_stem_extra_coverage
python -B -m ranking.stem_extra_coverage_experiment \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/32-stem-extra
```
