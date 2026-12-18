from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

# Сырая схема CSV REES46 (event_time парсим в TimestampType после очистки суффикса UTC)
RAW_EVENTS_SCHEMA = StructType([
    StructField("event_time", StringType(), True),
    StructField("event_type", StringType(), True),
    StructField("product_id", LongType(), True),
    StructField("category_id", LongType(), True),
    StructField("category_code", StringType(), True),
    StructField("brand", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("user_id", LongType(), True),
    StructField("user_session", StringType(), True),
])

# Ожидаемые поля после нормализации в Silver-слое
SILVER_REQUIRED_COLUMNS = (
    "event_time",
    "event_date",
    "event_type",
    "product_id",
    "category_id",
    "category_l1",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
)