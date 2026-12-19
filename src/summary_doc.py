"""Переносимая сводка текущего прогона без персональных данных."""
from pathlib import Path
from docx import Document
import pandas as pd


def build_report():
    root = Path(__file__).resolve().parents[1] / "results"
    doc = Document()
    doc.add_heading("ЛР 6. Сравнение моделей", 0)
    doc.add_paragraph("Сводка измерений. Полный балл означает выполнение формальных критериев теста.")
    headers = ["Модель", "Тесты", "Ошибки", "Балл", "Время, с", "Прогноз, $ / 1000"]
    table = doc.add_table(rows=0, cols=len(headers))
    table.style = "Table Grid"
    def row(values):
        for cell, value in zip(table.add_row().cells, values):
            cell.text = str(value)
    row(headers)
    for _, item in pd.read_csv(root / "summary.csv").fillna("—").iterrows():
        row(item[["model", "total_tests", "errors", "avg_score_0_2", "avg_latency_s", "cost_1k_req_usd"]])
    if (root / "repeats.csv").exists():
        for key, frame in pd.read_csv(root / "repeats.csv").groupby("provider"):
            doc.add_paragraph(f"{key} — успешных повторов {frame.error.isna().sum()} из {len(frame)}.")
    target = root / "summary.docx"
    doc.save(target)
    print(target)
