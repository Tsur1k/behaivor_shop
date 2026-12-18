from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

def _load_dotenv(env_file: str | Path = ".env", *, override: bool = False) -> None:
    path = Path(env_file)
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].strip()

        if override or key not in os.environ:
            os.environ[key] = value

def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default

@dataclass
class SparkConfig:
    master: str = "local[*]"
    driver_memory: str = "8g"
    shuffle_partitions: int = 8

@dataclass
class StorageConfig:
    raw_data_path: str = "data/raw/2019-Oct.csv"
    benchmark_dir: str = "artifacts/benchmark"
    silver_dir: str = "artifacts/silver/events_partitioned"
    gold_dir: str = "artifacts/gold/session_features"
    model_dir: str = "artifacts/models"
    minio_endpoint: str = "http://localhost:9000"
    minio_user: str = "admin"
    minio_password: str = "strongpassword123"
    minio_bucket: str = "ecommerce-lake"

@dataclass
class ClickHouseConfig:
    host: str = "localhost"
    port: int = 8123
    database: str = "ecommerce"
    user: str = "default"
    password: str = "clickhouse123"

@dataclass
class AppConfig:
    spark: SparkConfig
    storage: StorageConfig
    clickhouse: ClickHouseConfig

def load_config(env_file: str = ".env") -> AppConfig:
    _load_dotenv(env_file)

    return AppConfig(
        spark=SparkConfig(
            master=os.getenv("SPARK_MASTER", "local[*]"),
            driver_memory=os.getenv("SPARK_DRIVER_MEMORY", "8g"),
            shuffle_partitions=_env_int("SPARK_SHUFFLE_PARTITIONS", 8),
        ),
        storage=StorageConfig(
            raw_data_path=os.getenv("RAW_DATA_PATH", "data/raw/2019-Oct.csv"),
            benchmark_dir=os.getenv("BENCHMARK_DIR", "artifacts/benchmark"),
            silver_dir=os.getenv("SILVER_DIR", "artifacts/silver/events_partitioned"),
            gold_dir=os.getenv("GOLD_DIR", "artifacts/gold/session_features"),
            model_dir=os.getenv("MODEL_DIR", "artifacts/models"),
            minio_endpoint=os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),
            minio_user=os.getenv("MINIO_USER", "admin"),
            minio_password=os.getenv("MINIO_PASSWORD", "strongpassword123"),
            minio_bucket=os.getenv("MINIO_BUCKET", "ecommerce-lake"),
        ),
        clickhouse=ClickHouseConfig(
            host=os.getenv("CH_HOST", "localhost"),
            port=_env_int("CH_PORT", 8123),
            database=os.getenv("CH_DB", "ecommerce"),
            user=os.getenv("CH_USER", "default"),
            password=os.getenv("CH_PASSWORD", "clickhouse123"),
        ),
    )