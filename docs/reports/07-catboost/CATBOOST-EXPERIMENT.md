# Эксперимент 07 — CatBoostRanker

CatBoostRanker обучен на выдачах с действиями на тех же входных признаках, что Poisson-ветка версии 06. Код категории и локации подан числом. Использованы 160 деревьев глубины 6, шаг 0,1 и YetiRank в режиме NDCG с отсечкой 10 и линейными весами релевантности. Скоры CatBoost стандартизированы внутри выдачи перед смешиванием.

| Валидация | Версия 06 | CatBoost | 75% версии 06 + 25% CatBoost |
|---|---:|---:|---:|
| День 2 | 0.302347 | 0.303750 | 0.305195 |
| День 3 | 0.286918 | 0.293501 | 0.290206 |
| День 4 | 0.292426 | 0.300597 | 0.296621 |
| День 4, разрыв три дня | 0.284383 | 0.292378 | 0.292215 |
| Среднее дней 2–4 | 0.293897 | 0.299282 | 0.297341 |

## Прирост относительно версии 06

| Валидация | CatBoost, 95%-интервал Δ NDCG | Смесь, 95%-интервал Δ NDCG | CatBoost, Δ NDCG в выдачах с контактом | Смесь, Δ NDCG в выдачах с контактом |
|---|---:|---:|---:|---:|
| День 2 | [-0.002669, +0.005538] | [+0.001053, +0.004736] | -0.006601 | +0.001396 |
| День 3 | [+0.002658, +0.011019] | [+0.001408, +0.005160] | +0.027128 | +0.011140 |
| День 4 | [+0.004495, +0.011737] | [+0.002424, +0.005951] | +0.013495 | +0.004533 |
| День 4, разрыв три дня | [+0.003259, +0.012527] | [+0.005738, +0.009937] | -0.001230 | +0.014139 |

Парный bootstrap использует 1 000 перевыборок активных выдач внутри каждого сплита. Он оценивает неопределённость на этих днях. Сплит с разрывом использует для обучения только день 0. Оценки Stepik пока отсутствуют.

## Воспроизведение

```bash
data='DS Bootcamp Classic ML + LLM 27w1'
out=experiments/07-catboost
mkdir -p "$out/reproduced"
python -m ranking.catboost_rank --data "$data" --previous experiments/03-pctr-blend --output "$out/reproduced/metrics.jsonl"
python -m ranking.catboost_rank --data "$data" --previous experiments/06-idcg/submission-idcg.csv --candidate both --output "$out/reproduced"
for name in catboost blend-25; do
  python "$data/pack_submission.py" "$out/reproduced/submission-$name.csv" --candidates "$data/test.csv.gz" --output "$out/reproduced/submission-$name-top10.txt"
done
```
