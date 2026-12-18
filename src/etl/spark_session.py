from __future__ import annotations

from pyspark.sql import SparkSession

from src.config import AppConfig

def create_spark_session(
    cfg: AppConfig,
    app_name: str = "EcommerceConversionETL",
    *,
    enable_s3a: bool = True,
    compression: str = "snappy",
) -> SparkSession:
    """Создаёт SparkSession на базе AppConfig с поддержкой S3A (MinIO)."""
    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(cfg.spark.master)
        .config("spark.driver.memory", cfg.spark.driver_memory)
        .config("spark.sql.shuffle.partitions", str(cfg.spark.shuffle_partitions))
        .config("spark.sql.parquet.compression.codec", compression)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "true")
    )

    if enable_s3a:
        endpoint = cfg.storage.minio_endpoint
        ssl_enabled = "true" if endpoint.startswith("https://") else "false"
        builder = (
            builder
            .config("spark.hadoop.fs.s3a.endpoint", endpoint)
            .config("spark.hadoop.fs.s3a.access.key", cfg.storage.minio_user)
            .config("spark.hadoop.fs.s3a.secret.key", cfg.storage.minio_password)
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config("spark.hadoop.fs.s3a.connection.ssl.enabled", ssl_enabled)
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
            .config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
            )
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def s3a_uri(cfg: AppConfig, prefix: str) -> str:
    """Формирует путь вида s3a://<bucket>/<prefix>."""
    clean_prefix = prefix.strip("/")
    return f"s3a://{cfg.storage.minio_bucket}/{clean_prefix}"