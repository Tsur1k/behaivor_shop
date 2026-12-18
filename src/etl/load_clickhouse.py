from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.config import AppConfig, load_config
from src.etl.spark_session import create_spark_session

def build_session_gold_df(df_silver: DataFrame) -> DataFrame:
    """Формирует Gold-витрину на уровне сессии без утечки целевого факта покупки."""
    # Фиксируем факт покупки в сессии как label (целевая переменная)
    session_label = (
        df_silver.groupBy("user_id", "user_session")
        .agg(
            F.max(F.when(F.col("event_type") == "purchase", F.lit(1)).otherwise(F.lit(0))).alias("label"),
            F.min("event_date").alias("event_date"),
            F.min("event_time").alias("session_start_time"),
        )
    )

    # Признаки считаем только по событиям до первой покупки (если покупка была),
    # либо по всей сессии, если покупок не было — исключаем post-hoc утечку.
    df_with_first_purchase = df_silver.withColumn(
        "first_purchase_time",
        F.min(F.when(F.col("event_type") == "purchase", F.col("event_time"))).over(
            Window.partitionBy("user_id", "user_session")
        ),
    )

    df_pre_outcome = df_with_first_purchase.filter(
        F.col("first_purchase_time").isNull() | (F.col("event_time") < F.col("first_purchase_time"))
    )

    session_features = (
        df_pre_outcome.groupBy("user_id", "user_session")
        .agg(
            F.count("*").cast("int").alias("events_before"),
            F.sum(F.when(F.col("event_type") == "view", F.lit(1)).otherwise(F.lit(0)))
            .cast("int")
            .alias("views_before"),
            F.sum(F.when(F.col("event_type") == "cart", F.lit(1)).otherwise(F.lit(0)))
            .cast("int")
            .alias("carts_before"),
            F.coalesce(F.avg("price"), F.lit(0.0)).cast("float").alias("avg_price"),
            F.coalesce(F.max("price"), F.lit(0.0)).cast("float").alias("max_price"),
            F.coalesce(F.first("brand", ignorenulls=True), F.lit("unknown")).alias("brand"),
            F.coalesce(F.first("category_l1", ignorenulls=True), F.lit("unknown")).alias("category_l1"),
        )
    )

    gold_df = (
        session_label.join(session_features, on=["user_id", "user_session"], how="left")
        .fillna(
            {
                "events_before": 0,
                "views_before": 0,
                "carts_before": 0,
                "avg_price": 0.0,
                "max_price": 0.0,
                "brand": "unknown",
                "category_l1": "unknown",
                "label": 0,
            }
        )
        .withColumn("hour_of_day", F.hour("session_start_time").cast("int"))
        .withColumn(
            "is_weekend",
            F.when(F.dayofweek("event_date").isin(1, 7), F.lit(1)).otherwise(F.lit(0)).cast("int"),
        )
        .withColumn("label", F.col("label").cast("int"))
        .select(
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
        )
    )
    return gold_df

def _ch_query(cfg: AppConfig, sql: str, body: bytes | None = None) -> str:
    ch = cfg.clickhouse
    params = {"query": sql}
    url = f"http://{ch.host}:{ch.port}/?{urllib.parse.urlencode(params)}"
    headers = {
        "X-ClickHouse-User": ch.user,
        "X-ClickHouse-Key": ch.password,
    }
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8").strip()

def ensure_clickhouse_schema(cfg: AppConfig) -> None:
    db = cfg.clickhouse.database
    _ch_query(cfg, f"CREATE DATABASE IF NOT EXISTS {db}")
    ddl = f"""
    CREATE TABLE IF NOT EXISTS {db}.session_features
    (
        event_date       Date,
        user_id          UInt64,
        user_session     String,
        events_before    UInt32,
        views_before     UInt32,
        carts_before     UInt32,
        avg_price        Float32,
        max_price        Float32,
        brand            LowCardinality(String),
        category_l1      LowCardinality(String),
        hour_of_day      UInt8,
        is_weekend       UInt8,
        label            UInt8
    )
    ENGINE = MergeTree()
    PARTITION BY toYYYYMM(event_date)
    ORDER BY (event_date, user_id, user_session)
    """
    _ch_query(cfg, ddl)

def load_gold_to_clickhouse(cfg: AppConfig, gold_dir: Path, batch_size: int = 50_000) -> dict:
    ensure_clickhouse_schema(cfg)
    db = cfg.clickhouse.database
    table = f"{db}.session_features"

    # Собираем локальные Parquet-файлы Gold-витрины через pandas/pyarrow батчами
    import pandas as pd

    parquet_files = sorted(gold_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Нет parquet-файлов в Gold-витрине: {gold_dir}")

    df_pd = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    if df_pd.empty:
        return {"clickhouse_table": table, "rows_inserted": 0, "rows_in_table": 0}

    df_pd["event_date"] = pd.to_datetime(df_pd["event_date"]).dt.strftime("%Y-%m-%d")
    partitions = sorted({d[:7].replace("-", "") for d in df_pd["event_date"].unique()})

    # Идемпотентная перезапись затронутых партиций YYYYMM
    for ym in partitions:
        _ch_query(cfg, f"ALTER TABLE {table} DROP PARTITION IF EXISTS {ym}")

    inserted = 0
    for start in range(0, len(df_pd), batch_size):
        chunk = df_pd.iloc[start : start + batch_size]
        payload = chunk.to_json(orient="records", lines=True, date_format="iso").encode("utf-8")
        _ch_query(cfg, f"INSERT INTO {table} FORMAT JSONEachRow", body=payload)
        inserted += len(chunk)

    rows_in_table = int(_ch_query(cfg, f"SELECT count() FROM {table}"))
    return {
        "clickhouse_table": table,
        "partitions_replaced": partitions,
        "rows_inserted": inserted,
        "rows_in_table": rows_in_table,
    }

def run_load(cfg: AppConfig, *, skip_clickhouse: bool = False, batch_size: int = 50_000) -> dict:
    silver_dir = Path(cfg.storage.silver_dir)
    if not silver_dir.exists():
        raise FileNotFoundError(f"Не найден Silver-слой: {silver_dir}. Сначала запусти ingest_spark.")

    gold_dir = Path(cfg.storage.gold_dir)
    gold_dir.parent.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session(
        cfg,
        app_name="EcommerceBuildGoldAndLoadCH",
        enable_s3a=False,
        compression="snappy",
    )
    try:
        t0 = time.perf_counter()
        df_silver = spark.read.parquet(str(silver_dir))
        gold_df = build_session_gold_df(df_silver)

        (
            gold_df.write
            .mode("overwrite")
            .option("compression", "snappy")
            .partitionBy("event_date")
            .parquet(str(gold_dir))
        )
        gold_rows = spark.read.parquet(str(gold_dir)).count()
        gold_sec = round(time.perf_counter() - t0, 2)
    finally:
        spark.stop()

    result = {
        "gold_dir": str(gold_dir),
        "gold_rows": gold_rows,
        "gold_build_sec": gold_sec,
        "clickhouse_loaded": False,
    }

    if not skip_clickhouse:
        try:
            t_ch = time.perf_counter()
            ch_info = load_gold_to_clickhouse(cfg, gold_dir, batch_size=batch_size)
            result["clickhouse_loaded"] = True
            result["clickhouse_sec"] = round(time.perf_counter() - t_ch, 2)
            result["clickhouse"] = ch_info
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            result["clickhouse_error"] = str(exc)

    return result

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сборка Gold-витрины и загрузка в ClickHouse")
    parser.add_argument("--env-file", default=".env", help="Путь к .env файлу")
    parser.add_argument("--skip-clickhouse", action="store_true", help="Только сохранить Gold Parquet без ClickHouse")
    parser.add_argument("--batch-size", type=int, default=50_000, help="Размер батча для INSERT в ClickHouse")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    cfg = load_config(args.env_file)
    summary = run_load(cfg, skip_clickhouse=args.skip_clickhouse, batch_size=args.batch_size)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()