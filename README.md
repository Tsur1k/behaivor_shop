# ML-пайплайн: прогнозирование конверсии сессии в покупку

Сквозной ML-пайплайн для e-commerce: сырой CSV → Spark-ETL → Parquet (Silver/Gold) → LightGBM → отчёт. Всё работает на одной машине, запускается одной командой, рассчитано на повторные прогоны.

| Параметр | Значение |
| --- | --- |
| Данные | E-commerce events (Olist), ~33 млн событий, CSV ~4.2 ГБ |
| После очистки | ~33 млн событий, ~15.5 млн сессий, конверсия 3.48% |
| Хранилище | MinIO (S3-compatible) + ClickHouse 24.8 |
| Модель | LightGBM 4.7, 9 признаков, порог 0.09 |
| Качество (test) | ROC-AUC 0.71, PR-AUC 0.10, KS 0.30, F1 0.19 |
| Полный прогон | ~4 минуты: ETL ~180с, модель ~15с |

## Содержание

1. [Описание проекта](#1-описание-проекта)
2. [Хранение данных](#2-хранение-данных)
3. [Обработка данных](#3-обработка-данных)
4. [Обучение модели](#4-обучение-модели)
5. [Результаты и ограничения](#5-результаты-и-ограничения)
6. [Воспроизведение](#воспроизведение)
7. [Структура проекта](#структура-проекта)

---

## 1. Описание проекта

### 1.1 Бизнес-задача

Интернет-магазин теряет выручку, когда пользователи просматривают товары, добавляют их в корзину, но не совершают покупку. Решение: по поведенческим метрикам сессии (количество просмотров, добавлений в корзину, время суток, категория) оценить вероятность покупки и таргетировать маркетинговые кампании — скидки, ретаргетинг, push-уведомления.

**Целевая переменная:** бинарный флаг `label` — совершила ли сессия покупку (`purchase`).

Зачем результат бизнесу:

- **Таргетирование** — показывать скидки только сессиям с высокой вероятностью покупки, снижая CAC
- **Оптимизация бюджета** — не тратить рекламный бюджет на «холодные» сессии
- **Объяснимость** — gain-важность признаков (`carts_before`, `events_before`, `brand`) без «чёрного ящика»
- **Ранжирование** — модель калибрована, вероятность можно использовать как score для приоритизации

Ключевое требование к валидации: модель оценивается на **будущих** днях, а не на случайном split — иначе метрики завышены и не переносятся на новые периоды.

### 1.2 Данные: источник, тип, объём

| Характеристика | Значение |
| --- | --- |
| Источник | Olist E-commerce Events Dataset (Kaggle) |
| Объём | ~33 млн строк × 7 колонок, CSV ~4.2 ГБ |
| Период | 2019-10-01 — 2019-10-11 (11 дней) |
| Тип данных | табличные, смешанные: timestamps, категории, цены |
| Типы событий | `view`, `cart`, `purchase` |
| Пропуски | `brand`, `category_code` — частично отсутствуют |
| Дисбаланс | 3.48% покупок после агрегации по сессиям |

Сырые события и отбор в модель:

| `event_type` | Событий | В модели |
| --- | --- | --- |
| `view` | ~27 млн | ✔ агрегируется в признаки |
| `cart` | ~3 млн | ✔ агрегируется в признаки |
| `purchase` | ~1.1 млн | ✔ формирует `label` |

Объём и конверсия по дням (после агрегации в сессии):

| День | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Сессий | 144k | 140k | 130k | 165k | 152k | 150k | 141k | 164k | 160k | 155k | 48k |
| Конверсия, % | 3.22 | 3.30 | 3.57 | 3.91 | 3.55 | 3.55 | 3.54 | 3.35 | 3.37 | 3.42 | 3.64 |

Ранние и поздние дни дают сопоставимую конверсию (~3.5%) — дрейфа целевой переменной нет, что важно для валидации по времени.

### 1.3 Почему Spark (обоснование big-data фреймворка)

| Причина | Как проявляется в проекте |
| --- | --- |
| Объём | 4.2 ГБ CSV, ~33 млн строк; pandas потребовал бы кратно больше памяти на промежуточные копии |
| Декларативный ETL | очистка описана цепочкой трансформаций; оптимизацию (projection pushdown, pruning партиций) делает Catalyst |
| Масштабирование без переписывания | `local[*]` на ноутбуке и кластер — один и тот же код, меняется только `spark.master` |
| Грязный CSV | явные cast'ы, безопасная обработка дат `yyyy-MM-dd HH:mm:ss UTC`, обрезка пробелов |
| Общий формат с хранилищем | Spark пишет Parquet партициями, ClickHouse-загрузчик читает его через `pyarrow.dataset` |
| Бенчмарк кодеков | встроенная поддержка `none`/`snappy`/`gzip`/`zstd` в одном прогоне |

Честная оговорка: 33 млн строк — это «средние данные», и на одной машине тот же ETL можно сделать на polars быстрее. Spark выбран осознанно: (1) при росте до сотен миллионов строк или ежедневной инкрементальной загрузке код не меняется, меняется только master; (2) бенчмарк сжатия, кеширование и DAG — часть задания, и Spark делает это из коробки.

### 1.4 Архитектура: один узел, без облака

Всё выполняется локально: Spark работает в JVM на хосте, ClickHouse и MinIO — в Docker, модель и отчёт — обычные Python-процессы.

Компоненты и их роль:

| Компонент | Версия | Роль | Адрес/путь |
| --- | --- | --- | --- |
| Spark (local) | 4.3.0, JDK 17 | ETL: CSV → Parquet, бенчмарк, аудит | `local[*]`, UI :4040 во время работы |
| MinIO | latest | S3-совместимое хранилище для Silver/Gold | `localhost:9000` |
| ClickHouse | 24.8 | витрина для SQL-проверок | `localhost:8123` |
| LightGBM | 4.7.0 | модель вероятности покупки | `models/lgbm_model.txt` |
| boto3 | 1.45 | загрузка артефактов в MinIO | S3 API |
| matplotlib | 3.11 | графики для отчёта | `reports/figures/` |

### 1.5 Визуализации

Все графики строятся шагом `plots` и доступны в репозитории:

| Файл | Что показывает | Ссылка |
| --- | --- | --- |
| `roc_curve.png` | ROC-кривая на test split, AUC 0.71 | [raw](reports/figures/roc_curve.png) |
| `pr_curve.png` | precision-recall при дисбалансе 3.5%, AP 0.10 | [raw](reports/figures/pr_curve.png) |
| `confusion_matrix.png` | матрица ошибок при пороге 0.09 | [raw](reports/figures/confusion_matrix.png) |
| `feature_importance.png` | gain-важность 9 признаков | [raw](reports/figures/feature_importance.png) |
| `probability_hist.png` | распределение предсказанных вероятностей | [raw](reports/figures/probability_hist.png) |
| `storage_benchmark.png` | сравнение кодеков сжатия (none/snappy/gzip/zstd) | [raw](reports/figures/storage_benchmark.png) |

---

## 2. Хранение данных

### 2.1 Почему MinIO + ClickHouse

| Вариант | Плюсы | Минусы | Решение |
| --- | --- | --- | --- |
| **MinIO** | S3-совместимый API, можно подключить как `s3a://` в Spark, бесплатно, self-hosted | нет SQL поверх данных | **выбран** как Data Lake для Silver/Gold |
| **ClickHouse 24.8** | колоночное хранение, сжатие LZ4, MergeTree, быстрые агрегаты, HTTP-интерфейс | нет транзакций/UPDATE (для витрины не нужны) | **выбран** как аналитическая витрина |
| PostgreSQL | привычный SQL, транзакции | строковое хранение: срез `WHERE event_date = ...` читает всё | избыточен для аналитики |
| Parquet + DuckDB | быстро и без сервера | нет сервиса, ролей и конкурентного доступа | возможная альтернатива |
| Spark SQL поверх Parquet | тот же движок, что ETL | каждая проверка — отдельное Spark-приложение (десятки секунд) | слишком дорого |

Что даёт связка MinIO + ClickHouse в этом проекте: Silver/Gold лежат в Parquet на MinIO (переносимо между системами), а ClickHouse — единая точка правды для SQL-проверок: если цифры в модели и в витрине разошлись, это сразу видно.

### 2.2 Схема таблицы ClickHouse

DDL генерируется в `src/etl/load_clickhouse.py`, поэтому схема и загрузчик гарантированно совпадают:

| Группа | Колонок | Тип | Почему так |
| --- | --- | --- | --- |
| Служебные | 2 | `String`, `Date` | ключ сессии и дата |
| Целевая | 1 | `UInt8` | бинарный флаг покупки |
| Числовые признаки | 5 | `UInt32`, `Nullable(Float64)` | целые для счётчиков, float для цен |
| Временные | 2 | `UInt8` | час и выходной — компактные флаги |
| Категориальные | 2 | `LowCardinality(String)` | словари для brand/category_l1 |

### 2.3 Стратегия оптимизации хранения

| Приём | Что сделано | Эффект |
| --- | --- | --- |
| Партиционирование | `PARTITION BY event_date` в Parquet и ClickHouse | срез по дате читает только нужную партицию |
| Первичный ключ | `ORDER BY (event_date, cityHash64(user_session))` | данные отсортированы по дате, равномерное распределение сессий |
| Словарные типы | `LowCardinality(String)` для brand/category_l1 | вместо повторяющихся строк — словарь + коды |
| Точные типы | `UInt8`/`UInt32` для флагов и счётчиков | 1–4 байта вместо 8 |
| Гранулярность | `index_granularity = 8192` | стандарт MergeTree |
| Батчевая вставка | 200 000 строк на `INSERT` | десятки тысяч строк/с вместо поштучной вставки |
| Сжатие | Snappy в Parquet, LZ4 в ClickHouse | быстрый доступ при интерактивных срезах |
| Идемпотентность | загрузчик пересоздаёт таблицу (`DROP TABLE` + `CREATE`) | повторный прогон не задваивает строки |

### 2.4 Промежуточный слой: Parquet

Parquet — рабочий слой между Spark и ClickHouse:

- **колоночный** — загрузчик читает только 12 колонок витрины из 7 исходных (после агрегации)
- **сжатие snappy** — ~4.2 ГБ CSV → ~1.2 ГБ Parquet (в ~3.5 раза меньше)
- **партиции по `event_date`** — 11 каталогов, `pyarrow.dataset(partitioning="hive")` подхватывает их автоматически
- **схема** — типы зафиксированы при записи, повторный парсинг строк не нужен
- **воспроизводимость** — Parquet можно проверить независимо от ClickHouse

---

## 3. Обработка данных

### 3.1 Смена формата: CSV → Parquet

| Характеристика | Вход `data/raw_events.csv` | Выход `data/silver/` |
| --- | --- | --- |
| Размер | ~4.2 ГБ | ~1.2 ГБ (snappy) |
| Колонок | 7 (сырые) | 12 (с производными) |
| Типы | всё строки, даты с `UTC` | `timestamp`, `date`, `double`, `string` |
| Разбиение | один файл | 11 партиций `event_date=...` |
| Чтение для модели | полный парсинг | только нужные партиции |

Причины смены формата: колоночное чтение, отсутствие повторного парсинга строк, сжатие, партиции и возможность читать Parquet независимо от Spark. CSV остаётся только исходником — в ETL он читается один раз.

### 3.2 Схема и правила очистки

Схема задаётся кодом в `src/etl/schemas.py` (`RAW_EVENTS_SCHEMA`), а не выводится автоматически: `inferSchema=false` (иначе Spark проходит файл дважды), `mode=PERMISSIVE`.

| Правило | Реализация в `src/etl/ingest_spark.py` | Зачем |
| --- | --- | --- |
| Касты дат | `to_timestamp(regexp_replace(event_time, '\s+UTC$', ''), 'yyyy-MM-dd HH:mm:ss')` | безопасный парсинг с удалением суффикса UTC |
| Фильтр событий | `event_type IN ('view', 'cart', 'purchase')` | только релевантные события |
| Фильтр цен | `price IS NOT NULL AND price >= 0` | убираем артефакты |
| `category_l1` | `coalesce(element_at(split(category_code, '.'), 1), 'unknown')` | извлечение L1-категории из вложенного кода |
| `brand` | `coalesce(trim(brand), 'unknown')` | единый словарь вместо NULL |
| `user_session` | `coalesce(trim(user_session), 'unknown')` | защита от пустых ключей |
| `event_date` | `to_date(event_time)` | для партиционирования |
| Удаление дубликатов | `dropDuplicates([user_session, event_time, event_type, product_id])` | идемпотентность |
| Партиционирование | `partitionBy('event_date')` | pruning при фильтрации по датам |
| Репартиция перед дедупом | `repartition(8, 'user_session')` | предотвращает OOM на shuffle |

Результат: ~33 млн сырых событий → ~33 млн очищенных событий → ~15.5 млн сессий после агрегации. Пропуски в `brand` и `category_l1` заменяются на `'unknown'` — это нужно для `LowCardinality` в ClickHouse и для нативных категорий в LightGBM.

### 3.3 Сжатие: бенчмарк кодеков

| Кодек | Размер (МБ) | Экономия vs CSV | Запись (с) | Чтение (с) |
| --- | --- | --- | --- | --- |
| CSV (raw) | 4190.8 | — | — | — |
| Parquet (none) | 1009.5 | 75.9% | ~75 | ~7 |
| Parquet (snappy) | 1200.2 | 71.4% | ~28 | ~4 |
| Parquet (gzip) | 804.8 | 80.8% | ~34 | ~4 |
| Parquet (zstd) | 820.9 | 80.4% | ~26 | ~2 |
| **Silver (snappy + part)** | **604.5** | **85.6%** | **~30** | **~3** |

**Выбор:** Snappy + партиционирование по `event_date`. На уровне одиночного
кодека snappy проигрывает gzip/zstd по размеру, а без партиционирования даже
`none` (1200.2 против 1009.5) — из-за высокой энтропии UUID-полей (`user_session`,
`brand`). Но партиционирование по дате создаёт локальную однородность строк, и
тогда snappy сжимает эффективнее всех: итоговый Silver-слой занимает 604.5 МБ
(85.6% экономии).

![storage_benchmark](reports/figures/storage_benchmark.png)


### 3.4 Партиционирование

Партиция — дата события (`event_date`), и в Parquet, и в ClickHouse:

- Модель читает три среза (train ≤ 2019-10-07, val ≤ 2019-10-09, test > 2019-10-09) — Parquet и ClickHouse отсекают всё лишнее на уровне партиций
- Перезалив одного дня не требует пересборки всей витрины
- 11 файлов общим объёмом ~1.2 ГБ (в среднем ~110 МБ на день) — «мелких файлов» нет
- Неравномерность дней (48k сессий 11-го числа против 165k 4-го) не критична: объёмы малы, а задания читают партиции параллельно

### 3.5 Кеширование

`df_clean.persist(StorageLevel.MEMORY_AND_DISK)` вызывается сразу после фильтров, потому что дальше один и тот же DataFrame используется несколько раз: `count()` (дважды — для замера кеша), бенчмарк сжатия (4 прогона записи/чтения), запись Silver-слоя. Без кеша Spark пересчитывал бы разбор CSV и все трансформации каждый раз.

Уровень хранения `MEMORY_AND_DISK`: если данные не влезают в RAM, Spark автоматически spill'ит на диск — это предотвращает OOM-краши при росте объёма.

Результат бенчмарка кеширования:

| Действие | Время | Комментарий |
| --- | --- | --- |
| Первое `count()` | ~150–200 с | данные загружаются в кеш |
| Второе `count()` | ~2–5 с | данные уже в кеше |
| **Ускорение** | **~50–70×** | демонстрация работы persist |

### 3.6 DAG задания Spark
```pyspark
== Parsed Logical Plan ==
'Filter '`=`('event_type, purchase)
+- Relation [event_time#1905,event_type#1906,product_id#1907L,category_id#1908L,category_code#1909,brand#1910,price#1911,user_id#1912L,user_session#1913,category_l1#1914,event_date#1915] parquet

== Analyzed Logical Plan ==
event_time: timestamp, event_type: string, product_id: bigint, category_id: bigint, category_code: string, brand: string, price: double, user_id: bigint, user_session: string, category_l1: string, event_date: date
Filter (event_type#1906 = purchase)
+- Relation [event_time#1905,event_type#1906,product_id#1907L,category_id#1908L,category_code#1909,brand#1910,price#1911,user_id#1912L,user_session#1913,category_l1#1914,event_date#1915] parquet

== Optimized Logical Plan ==
Filter (isnotnull(event_type#1906) AND (event_type#1906 = purchase))
+- Relation [event_time#1905,event_type#1906,product_id#1907L,category_id#1908L,category_code#1909,brand#1910,price#1911,user_id#1912L,user_session#1913,category_l1#1914,event_date#1915] parquet

== Physical Plan ==
*(1) Filter (isnotnull(event_type#1906) AND (event_type#1906 = purchase))
+- *(1) ColumnarToRow
   +- FileScan parquet [event_time#1905,event_type#1906,product_id#1907L,category_id#1908L,category_code#1909,brand#1910,price#1911,user_id#1912L,user_session#1913,category_l1#1914,event_date#1915] Batched: true, DataFilters: [isnotnull(event_type#1906), (event_type#1906 = purchase)], Format: Parquet, Location: InMemoryFileIndex(1 paths)[file:/home/tsurik/training/python/behaivor_shop/data/silver], PartitionFilters: [], PushedFilters: [IsNotNull(event_type), EqualTo(event_type,purchase)], ReadSchema: struct<event_time:timestamp,event_type:string,product_id:bigint,category_id:bigint,category_code:...
```

Три задания, ~180 с на всё. Projection pushdown и pruning партиций применяет Catalyst; физический план виден в Spark UI (`localhost:4040`, пока идёт ETL) или сохраняется в `reports/spark_plan_silver.txt`. Отдельного шаффла в ETL нет: фильтры и `withColumn` — узкие трансформации, `groupBy` в `build_gold` — один агрегатный шаффл на 8 партиций.

### 3.7 Контроль качества после ETL

- **аудит входных событий** — все 3 типа событий (`view`, `cart`, `purchase`) попадают в `reports/benchmark_storage.json` вместе с количеством строк
- **бенчмарк сжатия** — 4 кодека, размеры и скорости записываются в JSON
- **физический план** — `reports/spark_plan_silver.txt` для проверки partition pruning
- **идемпотентность**: `overwrite` для Parquet — повторный прогон даёт те же цифры, а не удвоение строк

---

## 4. Обучение модели

### 4.1 Автоматизированный сценарий

Вся цепочка — последовательность команд, каждый шаг — отдельный процесс Python:

| Шаг | Команда | Что делает | Время |
| --- | --- | --- | --- |
| `etl` | `python -m src.etl.ingest_spark` | CSV → Parquet, бенчмарк, DAG | ~180 с |
| `gold` | `python -m src.etl.build_gold` | агрегация по сессиям, признаки | ~30 с |
| `model` | `python -m src.model.train_lgbm` | обучение, метрики | ~15 с |
| `plots` | `python -m src.model.plots` | генерация PNG | ~5 с |

Полезные режимы: `--skip-benchmark` (пропустить 4 прогона сжатия), `--upload-minio` (выгрузить Silver в MinIO через boto3), `--enable-s3a` (читать/писать Parquet напрямую в MinIO).

### 4.2 Библиотеки и окружение

| Библиотека | Версия | Роль |
| --- | --- | --- |
| Python | 3.12 | среда выполнения |
| PySpark | 4.3.0 (JDK 17) | ETL, бенчмарк, DAG |
| LightGBM | 4.7.0 | основная модель |
| scikit-learn | — | ROC-AUC, PR-AUC, метрики |
| pandas / numpy | 3.1 / 2.5 | подготовка матрицы признаков |
| matplotlib | 3.11 | графики для отчёта |
| boto3 | 1.45 | загрузка в MinIO |
| pyarrow | 26.0 | чтение Parquet |

Все версии зафиксированы в `pyproject.toml` и `uv.lock`; параметры Spark, MinIO и модели читаются из `.env` (см. `src/config.py`).

### 4.3 Схема модели и валидация

**Валидация — только по времени.** Случайный split в e-commerce завышает метрики: модель видит будущие сессии. Схема:

| Срез | Период | Сессий | Покупок | Конверсия | Назначение |
| --- | --- | --- | --- | --- | --- |
| train | ≤ 2019-10-07 | ~10.02M | ~360k | 3.53% | обучение |
| valid | 2019-10-08 — 09 | 3.24M | 100.9k | 3.36% | early stopping, подбор порога |
| test | > 2019-10-09 | 2.02M | 70.0k | 3.47% | финальная оценка |

Порог классификации подбирается по F1 на valid (получилось **0.09**) и применяется к test без изменений — иначе подбор порога на тесте был бы утечкой.

**Признаки:** 9, все известны в момент сессии.

| Группа | Признаки |
| --- | --- |
| Числовые (7) | `events_before`, `views_before`, `carts_before`, `avg_price`, `max_price`, `hour_of_day`, `is_weekend` |
| Категориальные (2) | `brand`, `category_l1` |

**Модель:** LightGBM, GBDT с нативными категориальными признаками.

**Обработка категориальных признаков:** `brand` и `category_l1` приводятся к `CategoricalDtype` с единым словарём — LightGBM строит разбиения по категориям без one-hot. Новые значения на инференсе уходят в `unknown`.

### 4.4 Результаты обучения

Обучение на ~1 млн строк × 9 признаков занимает ~15 с вместе с построением графиков и записью артефактов.

| Метрика | valid | **test** |
| --- | --- | --- |
| ROC-AUC | 0.718 | **0.710** |
| PR-AUC | 0.108 | **0.104** |
| KS | 0.314 | **0.305** |
| F1 (порог 0.09) | 0.198 | **0.191** |
| precision | 0.168 | **0.162** |
| recall | 0.240 | **0.234** |
| accuracy | 0.935 | **0.931** |
| Время обучения | — | 1.46 с |

Матрица ошибок на test при пороге 0.09: TN 186,748, FP 8,511, FN 5,381, TP 1,640 — модель ловит ~23% покупок, при этом precision 16% означает, что из 100 «горячих» сессий 16 совершат покупку (в 4.6 раза выше базовой конверсии 3.5%).

![roc_curve](reports/figures/roc_curve.png)
![pr_curve](reports/figures/pr_curve.png)
![confusion_matrix](reports/figures/confusion_matrix.png)

![feature_importance](reports/figures/feature_importance.png)

Логично: поведенческие признаки (`events_before`, `views_before`, `carts_before`) — основные драйверы, `brand` отражает предрасположенность к покупке по марке, `max_price` — ценовой сегмент.

---

## Воспроизведение

Требуется Linux/macOS, Python 3.12, JDK 17 (для Spark) и Docker (для MinIO/ClickHouse, опционально). Исходный файл `data/raw_events.csv` (Olist E-commerce Events, ~4.2 ГБ) скачивается с Kaggle вручную и кладётся в `data/`.

```bash
git clone https://github.com/Tsur1k/behaivor_shop
cd behaivor_shop

uv sync
cp .env.example .env  

docker-compose up -d

uv run python -m src.etl.ingest_spark

uv run python -m src.etl.build_gold

uv run python -m src.model.train_lgbm

uv run python -m src.model.plots

uv run python -m src.etl.ingest_spark --upload-minio

uv run python -m src.etl.load_clickhouse
```