from __future__ import annotations

import datetime as dt
import importlib.util
import shutil

import numpy as np
import pytest

from src.config import load_config
from src.etl.schemas import RAW_EVENTS_SCHEMA, SILVER_REQUIRED_COLUMNS
from src.model.data import (
    FEATURE_CATEGORICAL_COLS,
    FEATURE_NUMERIC_COLS,
    LABEL_COL,
    TemporalSplitConfig,
    assert_no_temporal_leakage,
    make_temporal_splits,
)
from src.model.metrics import (
    compute_binary_metrics_at_threshold,
    compute_ks_statistic,
    find_best_f1_threshold,
)

HAS_PYSPARK = importlib.util.find_spec("pyspark") is not None
HAS_JAVA = shutil.which("java") is not None
SPARK_AVAILABLE = HAS_PYSPARK and HAS_JAVA

def test_raw_schema_columns_and_types() -> None:
    field_map = {f.name: f.dataType.simpleString() for f in RAW_EVENTS_SCHEMA.fields}
    expected = {
        "event_time": "string",
        "event_type": "string",
        "product_id": "bigint",
        "category_id": "bigint",
        "category_code": "string",
        "brand": "string",
        "price": "double",
        "user_id": "bigint",
        "user_session": "string",
    }
    assert field_map == expected

def test_silver_required_columns_unique_and_non_empty() -> None:
    assert len(SILVER_REQUIRED_COLUMNS) > 0
    assert len(set(SILVER_REQUIRED_COLUMNS)) == len(SILVER_REQUIRED_COLUMNS)
    assert {"event_time", "event_date", "event_type", "user_id", "user_session"}.issubset(
        set(SILVER_REQUIRED_COLUMNS)
    )

def test_config_defaults_and_feature_lists() -> None:
    cfg = load_config("nonexistent.env")
    assert cfg.spark.shuffle_partitions >= 1
    assert cfg.clickhouse.port == 8123
    assert set(FEATURE_NUMERIC_COLS).isdisjoint(set(FEATURE_CATEGORICAL_COLS))
    assert LABEL_COL not in FEATURE_NUMERIC_COLS
    assert LABEL_COL not in FEATURE_CATEGORICAL_COLS

def test_metrics_threshold_and_ks_sanity() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    y_prob = np.array([0.05, 0.12, 0.20, 0.30, 0.65, 0.78, 0.85, 0.95], dtype=np.float64)

    ks = compute_ks_statistic(y_true, y_prob)
    assert ks > 0.8

    best_t = find_best_f1_threshold(y_true, y_prob)
    metrics = compute_binary_metrics_at_threshold(y_true, y_prob, best_t)
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"] == {"tn": 4, "fp": 0, "fn": 0, "tp": 4}

@pytest.mark.skipif(not SPARK_AVAILABLE, reason="Требуются установленные pyspark и java")
def test_temporal_splits_no_leakage_spark() -> None:
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("TestTemporalSplits")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    try:
        rows = [
            (dt.date(2019, 10, 1), 1, "s1", 2, 2, 0, 100.0, 100.0, "apple", "electronics", 10, 0, 0),
            (dt.date(2019, 10, 2), 2, "s2", 4, 2, 2, 200.0, 250.0, "samsung", "electronics", 14, 0, 1),
            (dt.date(2019, 10, 3), 3, "s3", 1, 1, 0, 50.0, 50.0, "sony", "appliances", 18, 0, 0),
            (dt.date(2019, 10, 4), 4, "s4", 5, 3, 2, 300.0, 300.0, "lg", "electronics", 20, 0, 1),
        ]
        cols = [
            "event_date",
            "user_id",
            "user_session",
            "events_before",
            "views_before",
            "carts_before",
            "avg_price",
            "max_price",
            "brand",
            "category_l1",
            "hour_of_day",
            "is_weekend",
            "label",
        ]
        df = spark.createDataFrame(rows, schema=cols)

        splits = make_temporal_splits(
            df,
            TemporalSplitConfig(train_end_date="2019-10-02", val_end_date="2019-10-03"),
        )
        assert_no_temporal_leakage(splits)

        assert splits.train.count() == 2
        assert splits.val.count() == 1
        assert splits.test.count() == 1

        train_dates = {r["event_date"] for r in splits.train.select("event_date").collect()}
        val_dates = {r["event_date"] for r in splits.val.select("event_date").collect()}
        test_dates = {r["event_date"] for r in splits.test.select("event_date").collect()}

        assert train_dates.isdisjoint(val_dates)
        assert val_dates.isdisjoint(test_dates)
        assert max(train_dates) < min(val_dates)
        assert max(val_dates) < min(test_dates)
    finally:
        spark.stop()


