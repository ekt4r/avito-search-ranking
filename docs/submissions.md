# Реестр сабмитов Avito DS Bootcamp

Пути указаны относительно корня проекта. Оценки приведены для отправок, результат которых сообщил участник.

| Эксперимент | Локальный NDCG@10 | CSV | Файл Stepik |
|---|---|---|---|
| 01 · LambdaRank + Poisson | 0,28722, день 4 | `DS Bootcamp Classic ML + LLM 27w1/submission.csv` | `DS Bootcamp Classic ML + LLM 27w1/submission-top10.txt` |
| 02 · Текст, история и двухэтапная модель | 0,29159, среднее дней 2–4 | `experiments/submission-improved.csv` | `experiments/submission-improved-top10.txt` |
| 03 · Эксперимент 02 + 10% pctr | 0,29216, среднее дней 2–4 | `experiments/03-pctr-blend/submission-pctr-10.csv` | `experiments/03-pctr-blend/submission-pctr-10-top10.txt` |
| 05 · Ансамбль 02 + 10% sqrt(pctr) | 0,29228, среднее дней 2–4 | `experiments/05-pctr-transforms/submission-pctr-sqrt-10.csv` | `experiments/05-pctr-transforms/submission-pctr-sqrt-10-top10.txt` |
| 06 · Poisson с весами 1 / IDCG@10 | 0,29390, среднее дней 2–4 | `experiments/06-idcg/submission-idcg.csv` | `experiments/06-idcg/submission-idcg-top10.txt` |
| 07a · CatBoostRanker | 0,29928, среднее дней 2–4 | `experiments/07-catboost/submission-catboost.csv` | `experiments/07-catboost/submission-catboost-top10.txt` |
| 07b · 75% версии 06 + 25% CatBoost | 0,29734, среднее дней 2–4 | `experiments/07-catboost/submission-blend-25.csv` | `experiments/07-catboost/submission-blend-25-top10.txt` |
| 08 · 75% CatBoost 07a + 25% версии 06 | 0,30045, среднее дней 2–4 | `experiments/08-categories/submission-blend-75.csv` | `experiments/08-categories/submission-blend-75-top10.txt` |
| 11 · Усреднение CatBoost после перемешивания | 0,30109, среднее дней 2–4 | `experiments/10-15-followups/submission-shuffle-average.csv` | `experiments/10-15-followups/submission-shuffle-average-top10.txt` |
| 15 · История слов и биграмм | 0,30127, среднее дней 2–4 | `experiments/10-15-followups/submission-word-history.csv` | `experiments/10-15-followups/submission-word-history-top10.txt` |
| 20b · История пары и объявления с давностью | 0,30124, среднее дней 2–4 | `experiments/20-23-features/submission-history-recency.csv` | `experiments/20-23-features/submission-history-recency-top10.txt` |
| 23 · Редкие совпадения и конфликты характеристик | 0,30122, среднее дней 2–4 | `experiments/20-23-features/submission-lexical.csv` | `experiments/20-23-features/submission-lexical-top10.txt` |
| 34 · Сходство заголовков в выдаче | 0.30164715 | `experiments/37-pairwise-query-title/full-test/submission-34.csv` | `experiments/37-pairwise-query-title/full-test/submission-34-top10.txt` |
| 37 · Парная модель | 0.30215239 | `experiments/37-pairwise-query-title/full-test/submission-37.csv` | `experiments/37-pairwise-query-title/full-test/submission-37-top10.txt` |
| 40 · Взаимодействия токенов | 0.30237120 | `experiments/40-query-title-cross-interactions/full-test/submission-40.csv` | `experiments/40-query-title-cross-interactions/full-test/submission-40-top10.txt` |

## Оценки Stepik

| Эксперимент | NDCG@10 | Выдач |
|---|---:|---:|
| 34 | 0.29635429 | 10 466 |
| 37 | **0.29730439** | 10 466 |
| 40 | 0.29717813 | 10 466 |

Оценки записаны со слов участника после отправок. Остальные строки реестра описывают локально сформированные файлы.
