from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from src.config import AppConfig, load_config
from src.etl.spark_session import create_spark_session
from src.model.data import (
    FEATURE_CATEGORICAL_COLS,
    FEATURE_NUMERIC_COLS,
    LABEL_COL,
    TemporalSplitConfig,
    assert_no_temporal_leakage,
    load_gold_dataframe,
    make_temporal_splits,
)
from src.model.metrics import evaluate_predictions

def _build_feature_stages() -> list:
    indexers = [
        StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        for col in FEATURE_CATEGORICAL_COLS
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{col}_idx" for col in FEATURE_CATEGORICAL_COLS],
        outputCols=[f"{col}_ohe" for col in FEATURE_CATEGORICAL_COLS],
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=[
            *FEATURE_NUMERIC_COLS,
            *(f"{col}_ohe" for col in FEATURE_CATEGORICAL_COLS),
        ],
        outputCol="raw_features",
        handleInvalid="keep",
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withStd=True,
        withMean=False,
    )
    return [[id631507879|*indexers], encoder, assembler, scaler]

def _add_class_weights(df):
    """Добавляет весовой столбец для компенсации дисбаланса классов в обучении."""
    counts = df.groupBy(LABEL_COL).count().collect()
    count_map = {int(r[LABEL_COL]): int(r["count"]) for r in counts}
    n0 = max(count_map.get(0, 1), 1)
    n1 = max(count_map.get(1, 1), 1)
    total = float(n0 + n1)
    w0 = total / (2.0 * n0)
    w1 = total / (2.0 * n1)
    return df.withColumn(
        "class_weight",
        F.when(F.col(LABEL_COL) == 1, F.lit(w1)).otherwise(F.lit(w0)),
    )

def run_train_spark(
    cfg: AppConfig,
    *,
    train_end_date: str | None = None,
    val_end_date: str | None = None,
    max_rows_per_split: int | None = None,
) -> dict[str, Any]:
    spark = create_spark_session(
        cfg,
        app_name="EcommerceSparkMLTraining",
        enable_s3a=False,
        compression="snappy",
    )

    try:
        df_gold = load_gold_dataframe(spark, cfg)
        splits = make_temporal_splits(
            df_gold,
            TemporalSplitConfig(train_end_date=train_end_date, val_end_date=val_end_date),
        )
        assert_no_temporal_leakage(splits)

        train_df = splits.train
        val_df = splits.val
        test_df = splits.test

        if max_rows_per_split is not None:
            train_df = train_df.limit(max_rows_per_split)
            val_df = val_df.limit(max_rows_per_split)
            test_df = test_df.limit(max_rows_per_split)

        train_weighted = _add_class_weights(train_df).persist(StorageLevel.MEMORY_AND_DISK)
        val_df = val_df.persist(StorageLevel.MEMORY_AND_DISK)
        test_df = test_df.persist(StorageLevel.MEMORY_AND_DISK)

        feature_stages = _build_feature_stages()

        candidates = {
            "spark_logreg": LogisticRegression(
                featuresCol="features",
                labelCol=LABEL_COL,
                weightCol="class_weight",
                maxIter=30,
                regParam=0.01,
            ),
            "spark_rf": RandomForestClassifier(
                featuresCol="features",
                labelCol=LABEL_COL,
                weightCol="class_weight",
                numTrees=40,
                maxDepth=6,
                seed=42,
            ),
            "spark_gbt": GBTClassifier(
                featuresCol="features",
                labelCol=LABEL_COL,
                weightCol="class_weight",
                maxIter=30,
                maxDepth=5,
                seed=42,
            ),
        }

        results: dict[str, Any] = {}
        fitted_models: dict[str, Any] = {}
        best_name = ""
        best_val_pr = -1.0

        for name, estimator in candidates.items():
            pipeline = Pipeline(stages=[*feature_stages, estimator])
            t0 = time.perf_counter()
            model = pipeline.fit(train_weighted)
            train_sec = round(time.perf_counter() - t0, 2)

            val_preds = model.transform(val_df)
            val_metrics = evaluate_predictions(val_preds, include_curves=False)
            best_threshold = val_metrics["at_best_f1"]["threshold"]

            test_preds = model.transform(test_df)
            test_metrics = evaluate_predictions(test_preds, threshold=best_threshold, include_curves=True)

            results[name] = {
                "train_sec": train_sec,
                "val": val_metrics,
                "test": test_metrics,
            }
            fitted_models[name] = model

            if val_metrics["pr_auc"] > best_val_pr:
                best_val_pr = val_metrics["pr_auc"]
                best_name = name

        model_root = Path(cfg.storage.model_dir)
        model_root.mkdir(parents=True, exist_ok=True)
        best_model_path = model_root / f"{best_name}_pipeline"
        if best_name in fitted_models:
            fitted_models[best_name].write().overwrite().save(str(best_model_path))

        best_meta = {
            "best_model": best_name,
            "model_path": str(best_model_path),
            "val_pr_auc": best_val_pr,
            "threshold": results[best_name]["test"]["at_best_f1"]["threshold"] if best_name else 0.5,
            "split_bounds": {
                "min_date": splits.min_date,
                "train_end_date": splits.train_end_date,
                "val_end_date": splits.val_end_date,
                "max_date": splits.max_date,
            },
            "numeric_features": list(FEATURE_NUMERIC_COLS),
            "categorical_features": list(FEATURE_CATEGORICAL_COLS),
        }

        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "spark_best_meta.json").write_text(
            json.dumps(best_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        reports_dir = Path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = reports_dir / "metrics.json"
        existing: dict[str, Any] = {}
        if metrics_path.exists():
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))

        existing["split_bounds"] = best_meta["split_bounds"]
        existing["spark_models"] = results
        existing["spark_best_model"] = best_name
        metrics_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

        train_weighted.unpersist()
        val_df.unpersist()
        test_df.unpersist()

        return {"best_model": best_name, "models": results, "meta": best_meta}
    finally:
        spark.stop()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение Spark MLlib моделей на временных сплитах")
    parser.add_argument("--env-file", default=".env", help="Путь к .env файлу")
    parser.add_argument("--train-end-date", default=None, help="Граница train (YYYY-MM-DD)")
    parser.add_argument("--val-end-date", default=None, help="Граница val (YYYY-MM-DD)")
    parser.add_argument("--max-rows-per-split", type=int, default=None, help="Ограничение строк на сплит")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    cfg = load_config(args.env_file)
    summary = run_train_spark(
        cfg,
        train_end_date=args.train_end_date,
        val_end_date=args.val_end_date,
        max_rows_per_split=args.max_rows_per_split,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()





