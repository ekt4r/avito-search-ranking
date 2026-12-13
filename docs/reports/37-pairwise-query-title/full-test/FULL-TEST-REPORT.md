# Полный test inference: #34 и #37

## Расчёт

Pairwise query/title ranker #37 обучен на всех 3 241 272 train-строках по тому же правилу пар, что в локальной валидации: максимум четыре loser-а на winner внутри выдачи, симметричные разности признаков, нулевые разности исключены. Получено 248 863 sampled и 239 594 эффективные пары. Для 979 632 test-строк посчитан margin, нормированный внутри `search_id`.

Итоговый кандидат получен без переобучения/пересчёта ветви #34: `score37 = score34 + 0.10 * z_margin`. Файл #34 в этой папке — тот же сохранённый full-test score из эксперимента 34. Оба файла проверены на уникальные ключи и полное совпадение множества `(search_id,item_id)` с test и `sample_submission.csv`; все scores конечны. Упаковщик Stepik принял оба файла. Оба текстовых пакета содержат одинаковый test fingerprint `e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c`.

Состав top‑10 относительно #34 изменился в 12 249 из 29 368 выдач (41.71%); порядок или состав изменились в 26 791 выдаче (91.22%). Число 4.50% из первоначального diagnostics — усреднённая доля заменённых позиций десятки, а не доля выдач; не следует трактовать его как частоту изменений выдачи. В test labels нет, поэтому для этого файла нельзя вычислить test NDCG или установить, какая версия лучше на скрытых метках. Актуальные внешние оценки собраны в реестре отправок.

## Файлы

- `submission-34.csv`, `submission-37.csv` — полные прогнозы для 979 632 пар.
- `submission-34-top10.txt`, `submission-37-top10.txt` — готовые Stepik-пакеты для сравнения.
- `diagnostics.json` — число train-пар, модель, покрытие margin и turnover.
- `ranking/pairwise_query_title_submission.py` — полный train/test inference runner.

Воспроизведение из корня проекта:

```bash
python -B -m ranking.pairwise_query_title_submission
python -B 'DS Bootcamp Classic ML + LLM 27w1/pack_submission.py' \
  experiments/37-pairwise-query-title/full-test/submission-34.csv \
  --candidates 'DS Bootcamp Classic ML + LLM 27w1/test.csv.gz' \
  --output experiments/37-pairwise-query-title/full-test/submission-34-top10.txt
python -B 'DS Bootcamp Classic ML + LLM 27w1/pack_submission.py' \
  experiments/37-pairwise-query-title/full-test/submission-37.csv \
  --candidates 'DS Bootcamp Classic ML + LLM 27w1/test.csv.gz' \
  --output experiments/37-pairwise-query-title/full-test/submission-37-top10.txt
```
