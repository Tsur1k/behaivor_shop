from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import boto3
from botocore.config import Config as BotoConfig
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from src.config import AppConfig, load_config
from src.etl.schemas import RAW_EVENTS_SCHEMA
from src.etl.spark_session import create_spark_session

def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

def to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024 * 1024), 2)

def upload_dir_to_minio(cfg: AppConfig, local_dir: Path, remote_prefix: str) -> int:
    """Выгружает локальную директорию артефактов в бакет MinIO по S3 API."""
    client = boto3.client(
        "s3",
        endpoint_url=cfg.storage.minio_endpoint,
        aws_access_key_id=cfg.storage.minio_user,
        aws_secret_access_key=cfg.storage.minio_password,
        config=BotoConfig(signature_version="s3v4"),
    )
    uploaded = 0
    clean_prefix = remote_prefix.strip("/")
    for file_path in local_dir.rglob("*"):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(local_dir).as_posix()
        key = f"{clean_prefix}/{rel}" if clean_prefix else rel
        client.upload_file(str(file_path), cfg.storage.minio_bucket, key)
        uploaded += 1
    return uploaded

def run_ingest(
    cfg: AppConfig,
    *,
    codecs: tuple[str, ...] = ("none", "snappy", "gzip", "zstd"),
    skip_benchmark: bool = False,
    upload_minio: bool = False,
    enable_s3a: bool = False,
) -> dict:
    raw_path = Path(cfg.storage.raw_data_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Не найден исходный CSV: {raw_path}")

    raw_size_bytes = raw_path.stat().st_size
    spark = create_spark_session(
        cfg,
        app_name="EcommerceIngestAndBenchmark",
        enable_s3a=enable_s3a,
        compression="snappy",
    )

    try:
        t_read_start = time.perf_counter()
        df_raw = (
            spark.read
            .option("header", True)
            .schema(RAW_EVENTS_SCHEMA)
            .csv(str(raw_path))
        )

        cleaned_ts = F.regexp_replace(F.trim(F.col("event_time")), r"\s+UTC$", "")
        df_clean = (
            df_raw
            .withColumn("event_time", F.to_timestamp(cleaned_ts, "yyyy-MM-dd HH:mm:ss"))
            .filter(
                F.col("event_time").isNotNull()
                & F.col("user_id").isNotNull()
                & F.col("product_id").isNotNull()
                & F.col("event_type").isin("view", "cart", "purchase")
            )
            .filter((F.col("price").isNotNull()) & (F.col("price") >= 0.0))
            .withColumn("event_date", F.to_date("event_time"))
            .withColumn(
                "category_l1",
                F.coalesce(F.element_at(F.split(F.col("category_code"), r"\."), 1), F.lit("unknown")),
            )
            .withColumn("brand", F.coalesce(F.trim(F.col("brand")), F.lit("unknown")))
            .withColumn("user_session", F.coalesce(F.trim(F.col("user_session")), F.lit("unknown")))
            .dropDuplicates(["user_session", "event_time", "event_type", "product_id"])
        )

        # Кеширование MEMORY_AND_DISK: замер первого и повторного действия
        df_clean.persist(StorageLevel.MEMORY_AND_DISK)
        t_first_start = time.perf_counter()
        rows_clean = df_clean.count()
        first_action_sec = round(time.perf_counter() - t_first_start, 2)

        t_cached_start = time.perf_counter()
        rows_cached = df_clean.count()
        cached_action_sec = round(time.perf_counter() - t_cached_start, 2)
        read_and_clean_sec = round(time.perf_counter() - t_read_start, 2)

        # Бенчмарк форматов и кодеков сжатия
        benchmark_results: list[dict] = []
        bench_root = Path(cfg.storage.benchmark_dir)
        bench_root.mkdir(parents=Tru


e, exist_ok=True)

        if not skip_benchmark:
            for codec in codecs:
                out_dir = bench_root / f"parquet_{codec}"
                t0 = time.perf_counter()
                (
                    df_clean.write
                    .mode("overwrite")
                    .option("compression", codec)
                    .parquet(str(out_dir))
                )
                write_sec = round(time.perf_counter() - t0, 2)

                t_r0 = time.perf_counter()
                cnt_check = spark.read.parquet(str(out_dir)).count()
                read_sec = round(time.perf_counter() - t_r0, 2)

                size_b = dir_size_bytes(out_dir)
                ratio_vs_csv = round((1.0 - size_b / raw_size_bytes) * 100, 2) if raw_size_bytes else 0.0
                benchmark_results.append({
                    "format": "parquet",
                    "codec": codec,
                    "size_mb": to_mb(size_b),
                    "savings_vs_csv_pct": ratio_vs_csv,
                    "write_sec": write_sec,
                    "read_sec": read_sec,
                    "rows": cnt_check,
                })

        # Партиционированный Silver-слой (Snappy + event_date)
        silver_dir = Path(cfg.storage.silver_dir)
        silver_dir.parent.mkdir(parents=True, exist_ok=True)
        t_silver_start = time.perf_counter()
        (
            df_clean.write
            .mode("overwrite")
            .option("compression", "snappy")
            .partitionBy("event_date")
            .parquet(str(silver_dir))
        )
        silver_write_sec = round(time.perf_counter() - t_silver_start, 2)

        # DAG / физический план для отчёта (проверка partition pruning)
        df_silver = spark.read.parquet(str(silver_dir)).filter(F.col("event_type") == "purchase")
        plan_text = df_silver._sc._jvm.PythonSQLUtils.explainString(
            df_silver._jdf.queryExecution(), "extended"
        )
        reports_dir = Path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "spark_plan_silver.txt").write_text(plan_text, encoding="utf-8")

        df_clean.unpersist()

        summary = {
            "raw_file": str(raw_path),
            "raw_size_mb": to_mb(raw_size_bytes),
            "rows_clean": rows_clean,
            "rows_cached_check": rows_cached,
            "read_and_clean_sec": read_and_clean_sec,
            "cache_first_action_sec": first_action_sec,
            "cache_second_action_sec": cached_action_sec,
            "silver_dir": str(silver_dir),
            "silver_size_mb": to_mb(dir_size_bytes(silver_dir)),
            "silver_write_sec": silver_write_sec,
            "benchmark": benchmark_results,
        }

        if upload_minio:
            uploaded_files = upload_dir_to_minio(cfg, silver_dir, "silver/events_partitioned")
            summary["minio_uploaded_files"] = uploaded_files

        (reports_dir / "benchmark_storage.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary
    finally:
        spark.stop()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spark ETL + бенчмарк хранения для E-commerce")
    parser.add_argument("--env-file", default=".env", help="Путь к .env файлу")
    parser.add_argument("--skip-benchmark", action="store_true", help="Пропустить прогон none/gzip/zstd")
    parser.add_argument("--upload-minio", action="store_true", help="Выгрузить Silver в MinIO через boto3")
    parser.add_argument("--enable-s3a", action="store_true", help="Включить hadoop-aws S3A в SparkSession")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    cfg = load_config(args.env_file)
    summary = run_ingest(
        cfg,
        skip_benchmark=args.skip_benchmark,
        upload_minio=args.upload_minio,
        enable_s3a=args.enable_s3a,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()