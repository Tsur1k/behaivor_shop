from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from src.config import AppConfig, load_config
from src.etl.spark_session import create_spark_session


def build_gold(cfg: AppConfig) -> dict:
    """Агрегирует Silver-слой по сессиям и создаёт Gold-витрину для модели."""
    silver_dir = Path(cfg.storage.silver_dir)
    if not silver_dir.exists():
        raise FileNotFoundError(f"Не найден Silver-слой: {silver_dir}")

    spark = create_spark_session(cfg, app_name="BuildGoldFeatures")

    try:
        df = spark.read.parquet(str(silver_dir))

        df_sorted = df.orderBy("user_session", "event_time")
        
        gold = (
            df_sorted
            .groupBy("user_session")
            .agg(
                F.count("*").alias("events_before"),
                F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("views_before"),
                F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("carts_before"),
                
                F.avg("price").alias("avg_price"),
                F.max("price").alias("max_price"),
                
                F.max("event_time").alias("last_event_time"),
                F.max("event_date").alias("event_date"),
                
                F.first("brand").alias("brand"),
                F.first("category_l1").alias("category_l1"),
                
                F.max(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("label"),
            )
        )

        gold = (
            gold
            .withColumn("hour_of_day", F.hour("last_event_time"))
            .withColumn("is_weekend", F.dayofweek("event_date").isin([1, 7]).cast("int"))
            .drop("last_event_time")
        )


        gold_dir = Path(cfg.storage.gold_dir)
        gold_dir.parent.mkdir(parents=True, exist_ok=True)
        
        t0 = __import__("time").perf_counter()
        gold.write.mode("overwrite").parquet(str(gold_dir))
        write_sec = round(__import__("time").perf_counter() - t0, 2)

        total_rows = gold.count()
        positive_rows = gold.filter(F.col("label") == 1).count()
        conversion_rate = round(positive_rows / total_rows * 100, 2) if total_rows > 0 else 0


        stats = {
            "gold_dir": str(gold_dir),
            "total_sessions": total_rows,
            "positive_sessions": positive_rows,
            "conversion_rate_pct": conversion_rate,
            "write_sec": write_sec,
        }

        # Сохраняем статистику
        reports_dir = Path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "gold_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return stats

    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Построение Gold-витрины из Silver-слоя")
    parser.add_argument("--env-file", default=".env", help="Путь к .env файлу")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.env_file)
    stats = build_gold(cfg)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()