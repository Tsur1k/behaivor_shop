from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from docx import Document
    from docx.shared import Inches, Pt
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Не установлен пакет python-docx. Установите его: pip install python-docx"
    ) from exc

def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for idx, h in enumerate(headers):
        table.rows[0].cells[idx].text = h
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = val
    doc.add_paragraph("")

def _tree_lines(root: Path, prefix: str = "", depth: int = 0, max_depth: int = 3) -> list[str]:
    if depth > max_depth or not root.exists():
        return []
    skip = {".git", "__pycache__", ".pytest_cache", "data", "artifacts", ".venv", "venv"}
    entries = sorted(
        [p for p in root.iterdir() if p.name not in skip],
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    lines: list[str] = []
    for i, entry in enumerate(entries):
        connector = "└── " if i == len(entries) - 1 else "├── "
        lines.append(f"{prefix}{connector}{entry.name}{'/' if entry.is_dir() else ''}")
        if entry.is_dir():
            ext = "    " if i == len(entries) - 1 else "│   "
            lines.extend(_tree_lines(entry, prefix + ext, depth + 1, max_depth))
    return lines

def build_docx(reports_dir: Path, out_path: Path, project_root: Path = Path(".")) -> Path:
    bench = _load_json(reports_dir / "benchmark_storage.json")
    metrics = _load_json(reports_dir / "metrics.json")
    timings = _load_json(reports_dir / "timings.json")

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    doc.add_heading("Итоговый проект: прогнозирование конверсии сессий e-commerce на Apache Spark", level=0)
    doc.add_paragraph(
        "Режим выполнения: локальный узел вычислений (local[*]). "
        "Временной сплит используется для исключения утечки данных из будущих периодов."
    )

    # 1. Описание проекта
    doc.add_heading("1. Описание проекта и данных", level=1)
    doc.add_paragraph(
        "Задача: бинарная классификация пользовательских сессий (факт покупки label=1 против отсутствия покупки label=0) "
        "по признакам, собранным строго до момента первой покупки. "
        "Источник данных: eCommerce Behavior Data from Multi Category Store (REES46, Kaggle)."
    )
    if bench:
        doc.add_paragraph(
            f"Исходный файл: {bench.get('raw_file', 'n/a')} ({bench.get('raw_size_mb', 0)} МБ); "
            f"очищенных строк: {bench.get('rows_clean', 0)}; "
            f"кэш MEMORY_AND_DISK: 1-й проход {bench.get('cache_first_action_sec', 0)} с, "
            f"2-й проход {bench.get('cache_second_action_sec', 0)} с."
        )

    # 2. Хранение данных
    doc.add_heading("2. Хранение данных и оптимизация", level=1)
    doc.add_paragraph(
        "Архитектура хранения включает объектное S3-совместимое хранилище MinIO (аналог Object Storage), "
        "слои Bronze/Silver/Gold в формате Parquet и аналитическую витрину ClickHouse (MergeTree, партиция toYYYYMM(event_date))."
    )
    bench_rows = bench.get("benchmark", [])
    if bench_rows:
        _add_table(
            doc,
            ["Формат", "Кодек", "Размер, МБ", "Экономия vs CSV, %", "Запись, с", "Чтение, с"],
            [
                [
                    str(r.get("format", "parquet")),
                    str(r.get("codec", "")),
                    str(r.get("size_mb", "")),
                    str(r.get("savings_vs_csv_pct", "")),
                    str(r.get("write_sec", "")),
                    str(r.get("read_sec", "")),
                ]
                for r in bench_rows
            ],
        )

    # 3. Обработка данных
    doc.add_heading("3. Обработка данных в Apache Spark", level=1)
    doc.add_paragraph(
        "Реализованы: явная схема RAW_EVENTS_SCHEMA (без inferSchema), очистка меток времени UTC и дубликатов, "
        "партиционирование Silver-слоя по event_date, кэширование MEMORY_AND_DISK с unpersist() "
        "и сохранение физического плана выполнения в reports/spark_plan_silver.txt."
    )

    # 4. Модели и метрики
    doc.add_heading("4. Обучение моделей и сравнение метрик", level=1)
    model_rows: list[list[str]] = []
    spark_models = metrics.get("spark_models", {})
    if isinstance(spark_models, dict):
        for name, payload in spark_models.items():
            test_m = payload.get("test", {})
            best_f1 = test_m.get("at_best_f1", {})
            model_rows.append([
                name,
                str(payload.get("train_sec", "")),
                str(test_m.get("roc_auc", "")),
                str(test_m.get("pr_auc", "")),
                str(test_m.get("ks", "")),
                str(best_f1.get("f1", "")),
                str(best_f1.get("threshold", "")),
            ])
    lgbm_m = metrics.get("lgbm")
    if isinstance(lgbm_m, dict):
        test_m = lgbm_m.get("test", {})
        best_f1 = test_m.get("at_best_f1", {})
        model_rows.append([
            "lgbm",
            str(lgbm_m.get("train_sec", "")),
            str(test_m.get("roc_auc", "")),
            str(test_m.get("pr_auc", "")),
            str(test_m.get("ks", "")),
            str(best_f1.get("f1", "")),
            str(best_f1.get("threshold", "")),
        ])
    if model_rows:
        _add_table(
            doc,
            ["Модель", "Время, с", "ROC-AUC", "PR-AUC", "KS", "F1 (test)", "Порог"],
            model_rows,
        )

    if timings:
        doc.add_paragraph("Время этапов пайплайна (с): " + json.dumps(timings, ensure_ascii=False))

    # 5. Визуализации
    doc.add_heading("5. Графики и визуализации", level=1)
    fig_names = [
        "storage_benchmark.png",
        "roc_curve.png",
        "pr_curve.png",
        "calibration.png",
        "confusion_matrix.png",
        "probability_hist.png",
        "feature_importance.png",
    ]
    fig_dir = reports_dir / "figures"
    added_any = False
    for fname in fig_names:
        fpath = fig_dir / fname
        if fpath.exists():
            doc.add_paragraph(fname)
            doc.add_picture(str(fpath), width=Inches(6.0))
            added_any = True
    if not added_any:
        doc.add_paragraph("Графики в reports/figures/ пока не сгенерированы.")

    # 6. Структура проекта и остановка ресурсов
    doc.add_heading("6. Структура каталогов и остановка ресурсов", level=1)
    tree = "\n".join(_tree_lines(project_root)) or "(каталог не найден)"
    doc.add_paragraph(tree)
    doc.add_paragraph(
        "Анализ затрат и остановка ресурсов: вычисления выполнены локально (0 ₽ в облаке). "
        "По завершении экспериментов контейнеры MinIO и ClickHouse останавливаются командой "
        "`docker compose down` (или `docker compose down -v` для очистки томов), сессия Spark завершается через `spark.stop()`."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сборка итогового отчёта .docx")
    parser.add_argument("--reports-dir", default="reports", help="Каталог с метриками и графиками")
    parser.add_argument("--out", default="reports/project_report.docx", help="Выходной .docx файл")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    out = build_docx(Path(args.reports_dir), Path(args.out), Path("."))
    print(f"Отчёт сохранён: {out}")

if __name__ == "__main__":
    main()





