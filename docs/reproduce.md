# Воспроизведение

Команды выполняются из корня проекта. Для финальной модели используйте Python 3.13.9 и установите зависимости через `python -m pip install -r requirements-reproduce.txt`. Для исследовательских прогонов с нейросетями установите зависимости из [requirements.txt](../requirements.txt). Положите `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` в папку набора. Прогнозы, кэши и журналы по умолчанию остаются в `experiments/`. Для повторного прогона используйте отдельную копию проекта или отдельные выходные пути там, где их принимает команда: часть скриптов сверяет и переиспользует сохранённые результаты, а часть ожидает, что выходного файла ещё нет.

## Собрать финальный файл #37 из исходных данных

Эта команда последовательно переобучает ветки #02, #06, #20b, #34 и #37, применяет преобразование pCTR #05 и запускает упаковщик из репозитория. Нужны только три файла набора. Промежуточные CSV находятся в выбранном выходном каталоге.

```bash
python -m ranking.reproduce_submission \
  --data 'DS Bootcamp Classic ML + LLM 27w1' \
  --output experiments/reproduced-37
```

Каталог должен быть новым или пустым. Готовый файл — `experiments/reproduced-37/submission-37-top10.txt`. Команда завершится с ненулевым кодом, если SHA-256 отличается от SHA-256 файла, получившего NDCG@10 = 0.29730439 на Stepik:

```text
56f3240f620b1ba576d904da541cc306c98ae71aa16cc12d191f7936f9f6c735
```

Для сравнения исходных файлов в таблице приведены их SHA-256 в исходном архиве:

| Файл | SHA-256 |
|---|---|
| `train.csv.gz` | `fa744dbefb700509a3905f1f2f768541f71368846681ffa4083a590fe2b467d8` |
| `test.csv.gz` | `77a09b9b08742985b896bce4761c7845cccf97dcf5a61f43bca470c36cefde48` |
| `sample_submission.csv` | `37291996208cacd7c8b7f8f09b74b565c734730b31c10931d0a616ca73adda38` |

Исторический запуск выполнен на macOS arm64, Python 3.13.9, с версиями библиотек из [requirements-reproduce.txt](../requirements-reproduce.txt). При запуске на другой ОС или архитектуре сверьте SHA-256. На обучение могут влиять сборки численных библиотек, а на байты TXT — версия zlib (в проверенном окружении 1.3.1) и переводы строк. Если байты отличаются, команда дополнительно сверяет отпечаток кандидатов и порядок top-10 внутри пакета.

## Проверка с исходного архива

В новом каталоге последовательно получены прогнозы #02, #05, #06, #20b, #34 и #37 из трёх файлов соревнования. Каждый CSV совпал побайтово с соответствующим локальным архивом эксперимента. Итоговый TXT (262 011 байт) также совпал побайтово. Полный прогноз содержит 979 632 пары, 29 368 выдач. Для проверки переобучения использовалось окружение macOS arm64, Python 3.13.9; запуск на Linux и Windows не проверялся.

## Повторить локальную валидацию

| Шаг | Что нужно получить | Откуда взять команды |
|---|---|---|
| 1 | Четыре validation Parquet в `experiments/03-pctr-blend/`, а также полный прогноз #02 | [#02](reports/EXPERIMENTS.md) и [#03](reports/03-pctr-blend/PCTR-EXPERIMENT.md) |
| 2 | Полный прогноз #06 в `experiments/06-idcg/submission-idcg.csv` | [#05](reports/RANKING-EXPERIMENTS-04-05.md) → [#06](reports/06-idcg/IDCG-EXPERIMENT.md) |
| 3 | `metrics.jsonl` в папках `10-15-followups/` и `20-23-features/`, а также `submission-history-recency.csv` в `20-23-features/` | [#09](reports/09-semantic/SEMANTIC-EXPERIMENT.md) создаёт кэш для [#10–15](reports/10-15-followups/FOLLOWUPS-EXPERIMENTS.md). Команды для второго журнала и полного прогноза #20b есть в [#20–23](reports/20-23-features/FEATURES-EXPERIMENTS-20-23.md). |
| 4 | Контрольные Parquet #25, #26 и #27, а также журналы #26 и #27 | Команды ниже. |
| 5 | Контрольные Parquet #34 и, если пройдены пороги, полный `submission-34.csv` | [#34](reports/34-peer-title-similarity/EXPERIMENT-34-REPORT.md). |

В исторических отчётах встречаются выходные файлы с префиксом `reproduced-`. Для передачи их следующим скриптам используйте имена из таблицы. В частности, в команде #02 укажите `--output experiments/submission-improved.csv`, а при экспорте #05 и #06 — `experiments/05-pctr-transforms/submission-pctr-sqrt-10.csv` и `experiments/06-idcg/submission-idcg.csv` соответственно. Для #20b используйте `--candidate 20_recency --output experiments/20-23-features/submission-history-recency.csv`. Перед запусками создавайте родительские папки для файлов.

После шагов 1–3:

```bash
data='DS Bootcamp Classic ML + LLM 27w1'

python -m ranking.finalist_blend --data "$data" \
  --previous experiments/03-pctr-blend \
  --output experiments/25-finalist-blend

python -m ranking.lexical_recency_blend --data "$data" \
  --output experiments/26-lexical-recency-blend

python -m ranking.position_match --data "$data" \
  --output experiments/27-position-match

python -m ranking.peer_title_similarity_experiment --data "$data"
python -m ranking.pairwise_query_title_experiment --data "$data"
```

Контрольные метрики и прогнозы сверяются между этапами, поэтому для сравнения нужно сохранять параметры моделей, версии библиотек и набор данных. Эти команды описывают локальную валидацию на исторических сплитах. Для воспроизведения отправленного файла используйте отдельную команду выше.

## Переобучить только парную модель #37

Если готов `experiments/34-peer-title-similarity/submission-34.csv`, для экспорта #37 достаточно этого CSV и файлов набора:

```bash
data='DS Bootcamp Classic ML + LLM 27w1'
out='experiments/37-pairwise-query-title/full-test'

python -m ranking.pairwise_query_title_submission --data "$data" --output-dir "$out"
python "$data/pack_submission.py" "$out/submission-37.csv" \
  --candidates "$data/test.csv.gz" \
  --output "$out/submission-37-top10.txt"
```

CSV содержит скор каждой тестовой пары, TXT — пакет, который загружается в Stepik. [Реестр отправок](submissions.md)

## Навигация по коду

- `ranking/baseline.py` — загрузка данных и базовые признаки. `ranking/improvements.py` — текст, размеченная история и ансамбль #02.
- `ranking/idcg_poisson.py` и `ranking/ranking_followups.py` — метрики, разбиения и табличные модели.
- `ranking/peer_title_similarity.py` и `ranking/pairwise_query_title.py` — признаки и линейная модель финального решения. Модули с суффиксами `_experiment` и `_submission` отвечают за валидацию и экспорт соответственно.
- `tests/` — сохранённые проверки. Команды запуска отдельных проверок приведены в соответствующих отчётах. [Реестр экспериментов](results.md)
