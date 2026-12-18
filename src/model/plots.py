from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

def _collect_models_with_curves(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Собирает словари test-метрик по всем моделям из reports/metrics.json."""
    models: dict[str, dict[str, Any]] = {}
    spark_models = metrics.get("spark_models")
    if isinstance(spark_models, dict):
        for name, payload in spark_models.items():
            if isinstance(payload, dict) and isinstance(payload.get("test"), dict):
                models[name] = payload["test"]

    lgbm = metrics.get("lgbm")
    if isinstance(lgbm, dict) and isinstance(lgbm.get("test"), dict):
        models["lgbm"] = lgbm["test"]

    return models

def _pick_primary_model(metrics: dict[str, Any], models: dict[str, dict[str, Any]]) -> str | None:
    if "lgbm" in models:
        return "lgbm"
    best_spark = metrics.get("spark_best_model")
    if isinstance(best_spark, str) and best_spark in models:
        return best_spark
    return next(iter(models), None)

def plot_roc_curves(models: dict[str, dict[str, Any]], out_path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    plotted = 0
    for name, test_m in models.items():
        pts = test_m.get("curves", {}).get("roc", [])
        if not pts:
            continue
        fpr = [p["fpr"] for p in pts]
        tpr = [p["tpr"] for p in pts]
        auc = test_m.get("roc_auc", 0.0)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.4f})")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return False

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random")
    ax.set_title("ROC Curves (Test Split)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True

def plot_pr_curves(models: dict[str, dict[str, Any]], out_path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    plotted = 0
    for name, test_m in models.items():
        pts = test_m.get("curves", {}).get("pr", [])
        if not pts:
            continue
        recall = [p["recall"] for p in pts]
        precision = [p["precision"] for p in pts]
        pr_auc = test_m.get("pr_auc", 0.0)
        ax.plot(recall, precision, linewidth=2, label=f"{name} (PR-AUC={pr_auc:.4f})")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return False

    ax.set_title("Precision-Recall Curves (Test Split)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True

def plot_calibration(model_name: str, test_m: dict[str, Any], out_path: Path) -> bool:
    bins = test_m.get("curves", {}).get("calibration", [])
    if not bins:
        return False

    pred_mean = [b["pred_mean"] for b in bins]
    emp_rate = [b["emp_rate"] for b in bins]
    counts = [b["count"] for b in bins]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Perfect calibration")
    ax.plot(pred_mean, emp_rate, marker="o", linewidth=2, label=model_name)
    for x, y, c in zip(pred_mean, emp_rate, counts):
        ax.annotate(f"n={c}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

    ax.set_title(f"Calibration Curve — {model_name}")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Conversion Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True

def plot_confusion_matrix(model_name: str, test_m: dict[str, Any], out_path: Path) -> bool:
    at_best = test_m.get("at_best_f1", {})
    cm = at_best.get("confusion_matrix")
    if not isinstance(cm, dict):
        return False

    matrix = np.array([
        [cm.get("tn", 0), cm.get("fp", 0)],
        [cm.get("fn", 0), cm.get("tp", 0)],
    ], dtype=np.int64)

    fig, ax = plt.subplots(figsize=(5.8, 5))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["0 (No Buy)", "1 (Purchase)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    threshold = at_best.get("threshold", 0.5)
    f1 = at_best.get("f1", 0.0)
    ax.set_title(f"Confusion Matrix — {model_name} (t={threshold}, F1={f1:.4f})")

    max_val = max(int(matrix.max()), 1)
    for r in range(2):
        for c in range(2):
            val = int(matrix[r, c])
            color = "white" if val > max_val * 0.5 else "black"
            ax.text(c, r, f"{val:,}".replace(",", " "), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True

def plot_probability_hist(model_name: str, test_m: dict[str, Any], out_path: Path) -> bool:
    bins = test_m.get("curves", {}).get("calibration", [])
    if not bins:
        return False

    centers = [b["pred_mean"] for b in bins]
    counts = [b["count"] for b in bins]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.bar(range(len(centers)), counts, tick_label=[f"b{i}" for i in range(len(centers))], color="#2b6cb0")
    ax.set_title(f"Predicted Probability Bin Counts — {model_name}")
    ax.set_xlabel("Probability Decile Bins")
    ax.set_ylabel("Sessions Count")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True

def plot_feature_importance(fi_path: Path, out_path: Path, top_n: int = 12) -> bool:
    if not fi_path.exists():
        return False
    df = pd.read_csv(fi_path)
    if df.empty or "feature" not in df.columns:
        return False

    metric_col = "importance_gain" if "importance_gain" in df.columns else df.columns[-1]
    top_df = df.sort_values(metric_col, ascending=False).head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top_df["feature"].astype(str), top_df[metric_col].astype(float), color="#2c7a7b")
    ax.set_title(f"Top {len(top_df)} Features by {metric_col}")
    ax.set_xlabel(metric_col)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True

def plot_storage_benchmark(bench_path: Path, out_path: Path) -> bool:
    bench = _load_json(bench_path)
    if not bench:
        return False

    items: list[tuple[str, float]] = []
    if "raw_size_mb" in bench:
        items.append(("CSV (raw)", float(bench["raw_size_mb"])))

    for row in bench.get("benchmark", []):
        codec = row.get("codec", "unknown")
        size_mb = float(row.get("size_mb", 0.0))
        items.append((f"Parquet ({codec})", size_mb))

    if "silver_size_mb" in bench:
        items.append(("Silver (snappy+part)", float(bench["silver_size_mb"])))

    if not items:
        return False

    labels = [x[0] for x in items]
    sizes = [x[1] for x in items]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(labels, sizes, color="#4a5568")
    ax.set_title("Storage Footprint Comparison (MB)")
    ax.set_ylabel("Size, MB")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True

def generate_all_plots(reports_dir: Path = Path("reports")) -> dict[str, bool]:
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = _load_json(reports_dir / "metrics.json")
    models = _collect_models_with_curves(metrics)
    primary = _pick_primary_model(metrics, models)

    status: dict[str, bool] = {
        "roc_curve.png": plot_roc_curves(models, fig_dir / "roc_curve.png") if models else False,
        "pr_curve.png": plot_pr_curves(models, fig_dir / "pr_curve.png") if models else False,
        "calibration.png": plot_calibration(primary, models[primary], fig_dir / "calibration.png") if primary else False,
        "confusion_matrix.png": plot_confusion_matrix(primary, models[primary], fig_dir / "confusion_matrix.png") if primary else False,
        "probability_hist.png": plot_probability_hist(primary, models[primary], fig_dir / "probability_hist.png") if primary else False,
        "feature_importance.png": plot_feature_importance(reports_dir / "feature_importance.csv", fig_dir / "feature_importance.png"),
        "storage_benchmark.png": plot_storage_benchmark(reports_dir / "benchmark_storage.json", fig_dir / "storage_benchmark.png"),
    }
    return status

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Генерация графиков отчёта в reports/figures/")
    parser.add_argument("--reports-dir", default="reports", help="Путь к каталогу reports")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    status = generate_all_plots(Path(args.reports_dir))
    print(json.dumps(status, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()


