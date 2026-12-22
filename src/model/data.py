from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import AppConfig

FEATURE_NUMERIC_COLS: tuple[str, ...] = (
    "events_before",
    #"views_before",
    "carts_before",
    "avg_price",
    "max_price",
    "hour_of_day",
    "is_weekend",
)

FEATURE_CATEGORICAL_COLS: tuple[str, ...] = (
    "brand",
    "category_l1",
)

LABEL_COL = "label"

frozen=True
class TemporalSplitConfig:
    """Границы временного сплита по дате сессии (включительно для train/val)."""

    train_end_date: str | None = None
    val_end_date: str | None = None
    val_ratio_if_auto: float = 0.15
    test_ratio_if_auto: float = 0.15

frozen=True
class DatasetSplits:
    train: DataFrame
    val: DataFrame
    test: DataFrame
    train_end_date: str
    val_end_date: str
    min_date: str
    max_date: str

def load_gold_dataframe(spark: SparkSession, cfg: AppConfig) -> DataFrame:
    """Загружает Gold-витрину из Parquet и приводит базовые типы."""
    gold_path = Path(cfg.storage.gold_dir)
    if not gold_path.exists():
        raise FileNotFoundError(f"Не найдена Gold-витрина: {gold_path}")

    df = spark.read.parquet(str(gold_path))
    return (
        df.withColumn("event_date", F.to_date("event_date"))
        .withColumn("label", F.col("label").cast("int"))
        .withColumn("brand", F.coalesce(F.trim(F.col("brand")), F.lit("unknown")))
        .withColumn("category_l1", F.coalesce(F.trim(F.col("category_l1")), F.lit("unknown")))
        .filter(F.col("event_date").isNotNull() & F.col("label").isin(0, 1))
    )

def _resolve_date_boundaries(
    df: DataFrame,
    split_cfg: TemporalSplitConfig,
) -> tuple[str, str, str, str]:
    bounds = df.agg(
        F.min("event_date").alias("min_d"),
        F.max("event_date").alias("max_d"),
    ).collect()[0]

    min_date = bounds["min_d"]
    max_date = bounds["max_d"]
    if min_date is None or max_date is None:
        raise ValueError("Gold-витрина пуста: не удалось определить границы event_date.")

    distinct_dates = [
        row["event_date"]
        for row in df.select("event_date").distinct().orderBy("event_date").collect()
    ]

    if split_cfg.train_end_date and split_cfg.val_end_date:
        train_end = split_cfg.train_end_date
        val_end = split_cfg.val_end_date
    else:
        n_dates = len(distinct_dates)
        if n_dates < 3:
            train_end = str(distinct_dates[0])
            val_end = str(distinct_dates[min(1, n_dates - 1)])
        else:
            test_days = max(1, int(round(n_dates * split_cfg.test_ratio_if_auto)))
            val_days = max(1, int(round(n_dates * split_cfg.val_ratio_if_auto)))
            train_idx = max(0, n_dates - test_days - val_days - 1)
            val_idx = max(train_idx, n_dates - test_days - 1)
            train_end = str(distinct_dates[train_idx])
            val_end = str(distinct_dates[val_idx])

    return str(min_date), str(max_date), train_end, val_end

def make_temporal_splits(
    df: DataFrame,
    split_cfg: TemporalSplitConfig | None = None,
) -> DatasetSplits:
    """Делит данные строго по времени: train <= train_end < val <= val_end < test."""
    cfg_split = split_cfg or TemporalSplitConfig()
    min_date, max_date, train_end, val_end = _resolve_date_boundaries(df, cfg_split)

    train_df = df.filter(F.col("event_date") <= F.lit(train_end))
    val_df = df.filter(
        (F.col("event_date") > F.lit(train_end)) & (F.col("event_date") <= F.lit(val_end))
    )
    test_df = df.filter(F.col("event_date") > F.lit(val_end))

    return DatasetSplits(
        train=train_df,
        val=val_df,
        test=test_df,
        train_end_date=train_end,
        val_end_date=val_end,
        min_date=min_date,
        max_date=max_date,
    )

def assert_no_temporal_leakage(splits: DatasetSplits) -> None:
    """Проверяет отсутствие пересечений дат межд


у train, val и test."""
    train_max = splits.train.agg(F.max("event_date").alias("d")).collect()[0]["d"]
    val_bounds = splits.val.agg(
        F.min("event_date").alias("min_d"),
        F.max("event_date").alias("max_d"),
    ).collect()[0]
    test_min = splits.test.agg(F.min("event_date").alias("d")).collect()[0]["d"]

    if train_max is not None and val_bounds["min_d"] is not None and train_max >= val_bounds["min_d"]:
        raise ValueError(f"Утечка времени между train ({train_max}) и val ({val_bounds['min_d']}).")
    if val_bounds["max_d"] is not None and test_min is not None and val_bounds["max_d"] >= test_min:
        raise ValueError(f"Утечка времени между val ({val_bounds['max_d']}) и test ({test_min}).")