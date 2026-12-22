from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import AppConfig, load_config
from src.model.data import (
    FEATURE_CATEGORICAL_COLS,
    FEATURE_NUMERIC_COLS,
    LABEL_COL,
    TemporalSplitConfig,
    _resolve_date_boundaries,
)
from src.model.metrics import (
    compute_binary_metrics_at_threshold,
    compute_curve_data,
    compute_ks_statistic,
    find_best_f1_threshold,
)

from sklearn.metrics import roc_auc_score, average_precision_score

def _read_gold_pandas(gold_dir: Path) -> pd.DataFrame:
    parquet_files = sorted(gold_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Нет parquet-файлов в Gold-витрине: {gold_dir}")

    df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    df["event_date"] = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d")
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    for col in FEATURE_CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown").astype(str).str.strip().replace("", "unknown").astype("category")

    for col in FEATURE_NUMERIC_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df[df[LABEL_COL].isin([0, 1])].copy()

def _resolve_splits_pandas(
    df: pd.DataFrame,
    train_end_date: str | None,
    val_end_date: str | None,
    models_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    meta_path = models_dir / "spark_best_meta.json"
    if (not train_end_date or not val_end_date) and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bounds = meta.get("split_bounds", {})
        train_end_date = train_end_date or bounds.get("train_end_date")
        val_end_date = val_end_date or bounds.get("val_end_date")

    dates = sorted(df["event_date"].unique().tolist())
    if not dates:
        raise ValueError("Gold-витрина пуста: нет дат для временного сплита.")

    min_date, max_date = dates[0], dates[-1]
    if train_end_date and val_end_date:
        train_end, val_end = train_end_date, val_end_date
    else:
        split_cfg = TemporalSplitConfig()
        n = len(dates)
        if n < 3:
            train_end = dates[0]
            val_end = dates[min(1, n - 1)]
        else:
            test_days = max(1, int(round(n * split_cfg.test_ratio_if_auto)))
            val_days = max(1, int(round(n * split_cfg.val_ratio_if_auto)))
            t_idx = max(0, n - test_days - val_days - 1)
            v_idx = max(t_idx, n - test_days - 1)
            train_end, val_end = dates[t_idx], dates[v_idx]

    train_df = df[df["event_date"] <= train_end]
    val_df = df[(df["event_date"] > train_end) & (df["event_date"] <= val_end)]
    test_df = df[df["event_date"] > val_end]

    bounds_out = {
        "min_date": min_date,
        "train_end_date": train_end,
        "val_end_date": val_end,
        "max_date": max_date,
    }
    return train_df, val_df, test_df, bounds_out

def _auc_pr_sklearn_free(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0 or np.sum(y_true == 1) == 0:
        return 0.0
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.sum(y_true == 1)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return round(float(np.sum((recall - recall_prev) * precision)), 6)

def _auc_roc_sklearn_free(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Mann-Whitney U через ранги со средними для связей
    ranks = pd.Series(y_prob).rank(method="average").to_numpy()
    pos_ranks_sum = float(np.sum(ranks[y_true == 1]))
    n_pos, n_neg = float(len(pos)), float(len(neg))
    auc = (pos_ranks_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 6)

def _eval_split(y_true: np.ndarray, y_prob: np.ndarray, threshold: float | None, include_curves: bool) -> dict[str, Any]:
    used_t = threshold if threshold is not None else find_best_f1_threshold(y_true, y_prob)
    res: dict[str, Any] = {
        "rows": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)) if len(y_true) else 0,
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "ks": compute_ks_statistic(y_true, y_prob),
        "at_0_5": compute_binary_metrics_at_threshold(y_true, y_prob, 0.5),
        "at_best_f1": compute_binary_metrics_at_threshold(y_true, y_prob, used_t),
    }
    if include_curves:
        res["curves"] = compute_curve_data(y_true, y_prob)
    return res

def run_train_lgbm(
    cfg: AppConfig,
    *,
    train_end_date: str | None = None,
    val_end_date: str | None = None,
    max_rows_per_split: int | None = None,
) -> dict[str, Any]:
    gold_dir = Path(cfg.storage.gold_dir)
    models_dir = Path("models")
    reports_dir = Path("reports")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = _read_gold_pandas(gold_dir)
    train_df, val_df, test_df, bounds = _resolve_splits_pandas(
        df, train_end_date, val_end_date, models_dir
    )

    if max_rows_per_split is not None:
        train_df = train_df.head(max_rows_per_split)
        val_df = val_df.head(max_rows_per_split)
        test_df = test_df.head(max_rows_per_split)

    feature_cols = [*FEATURE_NUMERIC_COLS, *FEATURE_CATEGORICAL_COLS]
    X_train, y_train = train_df[feature_cols], train_df[LABEL_COL].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df[LABEL_COL].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df[LABEL_COL].to_numpy()

    pos_cnt = max(int(np.sum(y_train == 1)), 1)
    neg_cnt = max(int(np.sum(y_train == 0)), 1)
    scale_pos_weight = neg_cnt / pos_cnt

    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50_000,
        colsample_bytree=0.8,
        subsample=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    t0 = time.perf_counter()
    callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False)] if len(X_val) > 0 and np.unique(y_val).size > 1 else None
    fit_kwargs: dict[str, Any] = {}
    if callbacks and len(X_val) > 0:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["callbacks"] = callbacks

    model.fit(X_train, y_train, **fit_kwargs)
    train_sec = round(time.perf_counter() - t0, 2)

    val_prob = model.predict_proba(X_val)[:, 1] if len(X_val) else np.array([])
    test_prob = model.predict_proba(X_test)[:, 1] if len(X_test) else np.array([])

    val_metrics = _eval_split(y_val, val_prob, threshold=None, include_curves=False)
    best_threshold = val_metrics["at_best_f1"]["threshold"]
    test_metrics = _eval_split(y_test, test_prob, threshold=best_threshold, include_curves=True)

    # Важность признаков
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "importance_gain": model.booster_.feature_importance(importance_type="gain"),
        "importance_split": model.booster_.feature_importance(importance_type="split"),
    }).sort_values("importance_gain", ascending=False)
    fi_df.to_csv(reports_dir / "feature_importance.csv", index=False)

    model_file = models_dir / "lgbm_model.txt"
    model.booster_.save_model(str(model_file))

    meta = {
        "model_type": "LightGBM",
        "model_file": str(model_file),
        "train_sec": train_sec,
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "scale_pos_weight": round(float(scale_pos_weight), 4),
        "threshold": best_threshold,
        "split_bounds": bounds,
        "features": feature_cols,
    }
    (models_dir / "lgbm_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = reports_dir / "metrics.json"
    existing: dict[str, Any] = {}
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
    existing.setdefault("split_bounds", bounds)
    existing["lgbm"] = {
        "train_sec": train_sec,
        "val": val_metrics,
        "test": test_metrics,
    }
    metrics_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"meta": meta, "val": val_metrics, "test": test_metrics}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение LightGBM на Gold-витрине e-commerce")
    parser.add_argument("--env-file", default=".env", help="Путь к .env файлу")
    parser.add_argument("--train-end-date", default=None, help="Граница train (YYYY-MM-DD)")
    parser.add_argument("--val-end-date", default=None, help="Граница val (YYYY-MM-DD)")
    parser.add_argument("--max-rows-per-split", type=int, default=None, help="Ограничение строк на сплит")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    cfg = load_config(args.env_file)
    summary = run_train_lgbm(
        cfg,
        train_end_date=args.train_end_date,
        val_end_date=args.val_end_date,
        max_rows_per_split=args.max_rows_per_split,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()





