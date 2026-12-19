"""Проверка тестов и сохранённых результатов без вызовов внешних API."""
import os
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def results():
    data = rows("results/raw_results.csv")
    repeats = rows("results/repeats.csv")
    print("Модель    Тестов    Балл 2/2   Повторы без ошибок")
    for provider in ("local", "cloud"):
        tests = [r for r in data if r["provider"] == provider]
        runs = [r for r in repeats if r["provider"] == provider]
        full = sum(int(r["score"]) == 2 for r in tests)
        ok = sum(not r["error"] for r in runs)
        print(f"{provider:8}  {len(tests):4}      {full:4}        {ok}/{len(runs)}")
    for r in repeats:
        if r["error"]:
            print(r["test_id"], "попытка", r["run"], r["error"][:8])


def check():
    run = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT, capture_output=True, encoding="utf8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    print(run.stderr.strip())
    run.check_returncode()
    print("\nПроверка по сохранённым файлам")
    results()


def save_report(number):
    import contextlib
    import io
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        print(f"ЛР {number}  |  python main.py --check")
        check()
    print(output.getvalue(), end="")
    (ROOT / f"LLM{number}_check.txt").write_text(output.getvalue(), encoding="utf8")
