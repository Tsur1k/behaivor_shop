from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    root = str(Path.cwd().resolve())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{existing}" if existing else root
    return env

def run_stage(name: str, cmd: list[str], env: dict[str, str]) -> float:
    print(f"\n»> [{name}] {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, check=False)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Этап '{name}' завершился с кодом {proc.returncode} (за {elapsed} с)")
    print(f"«< [{name}] готово за {elapsed} с")
    return elapsed

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сквозной запуск E-commerce Spark ML пайплайна")
    parser.add_argument("--env-file", default=".env", help="Путь к .env файлу")
    parser.add_argument("--skip-benchmark", action="store_true", help="Пропустить сравнение кодеков Parquet")
    parser.add_argument("--upload-minio", action="store_true", help="Выгрузить Silver в MinIO")
    parser.add_argument("--skip-clickhouse", action="store_true", help="Не грузить Gold-витрину в ClickHouse")
    parser.add_argument("--skip-lgbm", action="store_true", help="Пропустить обучение LightGBM")
    parser.add_argument("--skip-report", action="store_true", help="Пропустить сборку отчёта .docx")
    parser.add_argument("--max-rows-per-split", type=int, default=None, help="Лимит строк на сплит для теста")
    parser.add_argument("--report-out", default="reports/project_report.docx", help="Путь к итоговому .docx")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    env = _build_env()
    py = sys.executable

    stages: list[tuple[str, list[str]]] = []

    ingest_cmd = [py, "-m", "src.etl.ingest_spark", "--env-file", args.env_file]
    if args.skip_benchmark:
        ingest_cmd.append("--skip-benchmark")
    if args.upload_minio:
        ingest_cmd.append("--upload-minio")
    stages.append(("etl_ingest", ingest_cmd))

    ch_cmd = [py, "-m", "src.etl.load_clickhouse", "--env-file", args.env_file]
    if args.skip_clickhouse:
        ch_cmd.append("--skip-clickhouse")
    stages.append(("etl_gold_clickhouse", ch_cmd))

    spark_cmd = [py, "-m", "src.model.train_spark", "--env-file", args.env_file]
    if args.max_rows_per_split is not None:
        spark_cmd.extend(["--max-rows-per-split", str(args.max_rows_per_split)])
    stages.append(("train_spark", spark_cmd))

    if not args.skip_lgbm:
        lgbm_cmd = [py, "-m", "src.model.train_lgbm", "--env-file", args.env_file]
        if args.max_rows_per_split is not None:
            lgbm_cmd.extend(["--max-rows-per-split", str(args.max_rows_per_split)])
        stages.append(("train_lgbm", lgbm_cmd))

    stages.append(("plots", [py, "-m", "src.model.plots", "--reports-dir", "reports"]))

    if not args.skip_report:
        stages.append((
            "build_report",
            [py, "scripts/build_report.py", "--reports-dir", "reports", "--out", args.report_out],
        ))

    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    for name, cmd in stages:
        timings[name] = run_stage(name, cmd, env)

    timings["total_sec"] = round(time.perf_counter() - t_total, 2)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "timings.json").write_text(
        json.dumps(timings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== Итоговое время этапов ===")
    print(json.dumps(timings, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()