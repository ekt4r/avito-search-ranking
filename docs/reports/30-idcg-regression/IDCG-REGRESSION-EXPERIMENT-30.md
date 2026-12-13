# Experiment 30: direct regression on y and y/IDCG@10

## Hypothesis

Compare two standalone `regression_l2` LightGBM models with identical
features, rows, parameters and exposure-normalized weights. Both use all
candidates from training searches with positive IDCG@10. Each row has weight
`1 / search_size`, normalized to mean 1 over included rows. Model 30a predicts
`y`; model 30b predicts `y / IDCG@10`. Both use 68 rounds and score every
validation row with raw predictions. Scores are not clipped, standardized or
blended. The causal contrast is 30b minus 30a.

This differs from `idcg_poisson.py`: that experiment uses Poisson loss,
including an IDCG-weighted variant, whereas #30 changes the regression target
and equalizes each active search's total training weight.

## Evaluation

Four fixed splits: day 2, day 3, day 4 (gap 0), and day 4 (gap 3). Rolling
history features were built strictly from prior days for each training row and
from days before the validation cutoff for validation. The text corpus uses
all unlabeled training titles, matching the established feature protocol.
The cached v06 branch is a control only; 30a/30b predictions are standalone.
Keys, labels, and stored controls were validated for every split.

## Results

| Model | Mean NDCG, days 2–4 | Mean Contact NDCG | Day 4 NDCG, gap 3 |
| --- | ---: | ---: | ---: |
| v08 | 0.30045431 | 0.37125702 | 0.29452343 |
| 15 word history | 0.30127318 | 0.37081381 | 0.29383683 |
| 26 blend | 0.30154825 | 0.37413785 | 0.29595727 |
| 30a, target y | 0.29132937 | 0.36376063 | 0.27997728 |
| 30b, target y/IDCG | 0.29223411 | 0.36384440 | 0.27908420 |

30b improves mean NDCG over 30a by 0.00090474, but the paired 95% search
bootstrap interval is [-0.00127093, 0.00308117], which includes zero. Against
v15, 30b's NDCG interval is [-0.01129985, -0.00696616]. All three acceptance
gates fail: mean NDCG is below #26's 0.30154824966988364, mean Contact NDCG is
below 20b's 0.37211938186230703, and gap NDCG is below 20b's
0.2960029358498475. Local test CSV/TXT were not exported; no external
submission was made.

Per-split all/contact metrics, paired intervals (including the gap split),
active/contact counts, and one-action/multiple-action diagnostics are in
`metrics.jsonl` and `summary.json`.

## Reproduction

```bash
python -B -m tests.test_idcg_regression
python -B -m ranking.idcg_regression_experiment \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/30-idcg-regression
```
