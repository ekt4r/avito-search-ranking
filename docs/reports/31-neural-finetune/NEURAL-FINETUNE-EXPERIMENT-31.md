# Experiment 31: frozen vs fine-tuned ruBERT cross-encoder

## Setup

Two matched listwise cross-encoders reranked the pCTR top-20 per search. Both used the same `cointegrated/rubert-tiny2` local revision, tokenizer, tabular features, shortlist, group batches, seed, one epoch, and listwise cross-entropy target `y / sum(y)`. Branch 31a froze the encoder; 31b updated only the last encoder layer. The full list retained the pCTR order below rank 20. No network download or external submission was used.

The feature and corpus protocol was held equal to the historical pipeline: tabular statistics were fit on shortlisted training rows; shared text-frequency features use unlabeled training titles from all days. Validation history used each split's frozen cutoff.

## Results

| Model | Mean NDCG, days 2–4 | Mean Contact NDCG | Day 4 gap-3 NDCG |
| --- | ---: | ---: | ---: |
| #26 blend | 0.30154825 | 0.37413785 | 0.29595727 |
| 31a frozen encoder | 0.28697216 | 0.35021091 | 0.28288706 |
| 31b last-layer fine-tuning | 0.28645229 | 0.34865535 | 0.28301485 |

The paired mean NDCG difference (31b−31a) over days 2–4 was −0.00051987, with a 95% search-bootstrap interval of [−0.00104892, −0.00000229]. The interval is just below zero. Per-split paired intervals and complete metrics are in `summary.json` and `metrics.jsonl`.

All three promotion gates failed for 31b: mean NDCG was 0.01509596 below #26, mean Contact NDCG was 0.02346404 below 20b, and day 4 gap-3 NDCG was 0.01298809 below 20b. The shortlist retained 69.5–73.2% of action rows and 68.9–75.3% of contact rows across the four splits; the top-20 oracle scores show substantial headroom, but the learned scorer did not use it effectively. No submission file was exported.

## Reproduction

```bash
python -B -m ranking.neural_finetune \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/31-neural-finetune
```
