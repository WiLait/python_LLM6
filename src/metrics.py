import os
import io
import tokenize
import keyword
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference
from PIL import Image, ImageDraw, ImageFont


def choose_backend(task: dict) -> str:
    """
    Простое правило маршрутизации запросов для гибридной архитектуры (Раздел 9 ЛР6).
    Проверка выполняется программно до отправки текста в модель.
    """
    if task.get("contains_personal_data") is not False:
        return "local"
    if task.get("confidentiality") != "public":
        return "local"
    if task.get("complexity") == "high" and task.get("approved") is True:
        return "cloud"
    return "local"


def _export_excel(results_dir, summary_df, raw_df, rep_df, rep_summary_df):
    """Создаёт аккуратную Excel-книгу results_all.xlsx со сводкой, сырыми данными, повторами и графиками."""
    wb = Workbook()
    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    hdr_fill = PatternFill("solid", fgColor="E9EDF4")
    hdr_font = Font(name="Times New Roman", size=11, bold=True, color="000000")
    body_font = Font(name="Times New Roman", size=11, color="000000")

    def write_df_sheet(ws, df_in, col_renames=None):
        df_use = df_in.rename(columns=col_renames) if col_renames else df_in.copy()
        headers = list(df_use.columns)
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=col_idx)
            c.font = hdr_font
            c.fill = hdr_fill
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = border

        for row_idx, row in enumerate(df_use.itertuples(index=False), start=2):
            for col_idx, val in enumerate(row, start=1):
                if pd.isna(val):
                    val = "-"
                c = ws.cell(row=row_idx, column=col_idx, value=val)
                if isinstance(val, str):
                    c.data_type = "s"
                c.font = body_font
                c.alignment = Alignment(vertical="center", wrap_text=(col_idx >= len(headers) - 1))
                c.border = border

        for col_idx, h in enumerate(headers, start=1):
            max_len = max([len(str(h))] + [min(len(str(v)), 45) for v in df_use.iloc[:, col_idx - 1]])
            ws.column_dimensions[get_column_letter(col_idx)].width = max(12, min(max_len + 4, 48))

    # Лист 1: Сводка
    ws1 = wb.active
    ws1.title = "Сводка"
    write_df_sheet(
        ws1,
        summary_df,
        {
            "provider": "Тип",
            "model": "Модель",
            "total_tests": "Тестов",
            "errors": "Ошибок",
            "avg_score_0_2": "Средний балл (0-2)",
            "full_correct_pct": "Оценка 2 из 2, %",
            "avg_latency_s": "Средняя задержка, с",
            "median_latency_s": "Медиана задержки, с",
            "avg_ttft_s": "Средний TTFT, с",
            "avg_tokens_per_sec": "Скорость, токен/с",
            "avg_in_tokens": "Вх. токенов (ср.)",
            "avg_out_tokens": "Вых. токенов (ср.)",
            "avg_ram_gb": "RAM, ГБ",
            "max_vram_mb": "VRAM макс, МиБ",
            "cost_test_set_usd": "Расч. цена 20 тес., $",
            "cost_1k_req_usd": "Расч. цена 1 000, $",
            "cost_100k_req_usd": "Расч. цена 100 000, $",
        },
    )

    # Встроенная Excel-диаграмма задержек на Листе 1
    chart = BarChart()
    chart.title = "Сравнение средней задержки (с)"
    chart.y_axis.title = "Секунды"
    data_ref = Reference(ws1, min_col=7, min_row=1, max_row=len(summary_df) + 1)
    cats_ref = Reference(ws1, min_col=1, min_row=2, max_row=len(summary_df) + 1)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.legend = None
    ws1.add_chart(chart, "A6")

    # Лист 2: 20 тестов (сырые)
    ws2 = wb.create_sheet("20 тестов (сырые)")
    cols_keep = [
        "test_id", "type", "provider", "model", "score", "latency_s", "ttft_s",
        "effective_tps", "in_tokens", "out_tokens", "cost_usd", "ram_used_gb", "vram_used_mb", "answer", "error"
    ]
    cols_present = [c for c in cols_keep if c in raw_df.columns]
    write_df_sheet(ws2, raw_df[cols_present])

    # Лист 3: Повторные замеры
    if rep_df is not None:
        ws3 = wb.create_sheet("Повторные замеры")
        write_df_sheet(ws3, rep_df)
    if rep_summary_df is not None:
        ws4 = wb.create_sheet("Сводка повторов")
        write_df_sheet(ws4, rep_summary_df)

    xlsx_path = os.path.join(results_dir, "results_all.xlsx")
    wb.save(xlsx_path)
    return xlsx_path


def analyze_results():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")
    raw_path = os.path.join(results_dir, "raw_results.csv")
    repeats_path = os.path.join(results_dir, "repeats.csv")
    charts_dir = os.path.join(results_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    if not os.path.exists(raw_path):
        print(f"Файл {raw_path} не найден. Сначала запустите бенчмарк (benchmark.py).")
        return

    import json
    df = pd.read_csv(raw_path)
    with open(os.path.join(results_dir, "env_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    cloud = df.provider.eq("cloud")
    df.loc[cloud, "cost_usd"] = (df.in_tokens * info["price_input_1m_usd"] +
                                  df.out_tokens * info["price_output_1m_usd"])[cloud] / 1e6
    if "out_tokens" in df.columns and "latency_s" in df.columns:
        df["effective_tps"] = (df["out_tokens"] / df["latency_s"]).round(2)
    else:
        df["effective_tps"] = df.get("tokens_per_sec")

    summary_rows = []
    for provider in ["local", "cloud"]:
        grp = df[df["provider"] == provider]
        if grp.empty:
            continue
        ok = grp[grp["error"].isna()]
        n_ok = len(ok)
        avg_cost_req = ok["cost_usd"].mean() if n_ok else 0.0
        total_cost_set = ok["cost_usd"].sum() if n_ok else 0.0

        summary_rows.append({
            "provider": provider,
            "model": grp["model"].iloc[0],
            "total_tests": len(grp),
            "errors": int(grp["error"].notna().sum()),
            "avg_score_0_2": round(ok["score"].mean(), 3) if n_ok else None,
            "full_correct_pct": round((ok["score"] == 2).mean() * 100, 1) if n_ok else None,
            "avg_latency_s": round(ok["latency_s"].mean(), 3) if n_ok else None,
            "median_latency_s": round(ok["latency_s"].median(), 3) if n_ok else None,
            "avg_ttft_s": round(ok["ttft_s"].dropna().mean(), 3) if ok["ttft_s"].notna().any() else None,
            "avg_tokens_per_sec": round(ok["effective_tps"].dropna().mean(), 2) if ok["effective_tps"].notna().any() else None,
            "avg_in_tokens": round(ok["in_tokens"].dropna().mean(), 1) if ok["in_tokens"].notna().any() else None,
            "avg_out_tokens": round(ok["out_tokens"].dropna().mean(), 1) if ok["out_tokens"].notna().any() else None,
            "avg_ram_gb": round(ok["ram_used_gb"].dropna().mean(), 2) if ok["ram_used_gb"].notna().any() else None,
            "max_vram_mb": int(ok["vram_used_mb"].dropna().max()) if ok["vram_used_mb"].notna().any() else None,
            "cost_test_set_usd": round(total_cost_set, 9),
            "cost_1k_req_usd": round(avg_cost_req * 1_000, 6),
            "cost_100k_req_usd": round(avg_cost_req * 100_000, 2),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(results_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    rep_df = None
    rep_summary = None
    if os.path.exists(repeats_path):
        rep_df = pd.read_csv(repeats_path)
        rep_summary = (
            rep_df.groupby(["provider", "test_id"])["latency_s"]
            .agg(["size", "count", "mean", "std", "min", "max"])
            .round(3)
            .reset_index()
        )
        rep_summary["failed"] = rep_summary["size"] - rep_summary["count"]
        rep_summary.to_csv(os.path.join(results_dir, "repeats_summary.csv"), index=False, encoding="utf-8-sig")

    # Экспорт в Excel
    xlsx_path = _export_excel(results_dir, summary_df, df, rep_df, rep_summary)

    if len(summary_df) != 2 or summary_df.avg_latency_s.isna().any():
        print("Для графиков нужны успешные ответы обеих моделей")
        return
    # Единый строгий стиль графиков (как в Excel / академических работах)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    COLOR_LOC = "#4472C4"  # стандартный синий Excel
    COLOR_CLO = "#ED7D31"  # стандартный оранжевый Excel

    # --- График 1: Среднее качество по типам заданий ---
    type_labels = {
        "classification": "Классификация",
        "extraction": "Извлечение JSON",
        "analysis": "Анализ ИБ",
        "code": "Код Python",
    }
    piv = df[df.error.isna()].pivot_table(index="type", columns="provider", values="score", aggfunc="mean")
    piv = piv.reindex(["classification", "extraction", "analysis", "code"])
    x = range(len(piv.index))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    b1 = ax.bar([i - w / 2 for i in x], piv["local"], width=w, label="Локальная", color=COLOR_LOC)
    b2 = ax.bar([i + w / 2 for i in x], piv["cloud"], width=w, label="Облачная", color=COLOR_CLO)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels([type_labels[t] for t in piv.index])
    ax.set_ylim(0, 2.35)
    ax.set_ylabel("Средний балл (из 2)")
    ax.set_title("Среднее качество ответов по типам заданий")
    ax.legend(frameon=True, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(os.path.join(charts_dir, "quality_by_type.png"), dpi=160)
    plt.close()

    # --- График 2: Сравнение средней и медианной задержки + TTFT (стандартная столбчатая диаграмма) ---
    loc_r = summary_df[summary_df["provider"] == "local"].iloc[0]
    clo_r = summary_df[summary_df["provider"] == "cloud"].iloc[0]
    metrics_names = ["Средняя задержка", "Медианная задержка", "Время 1-го токена (TTFT)"]
    loc_vals = [loc_r["avg_latency_s"], loc_r["median_latency_s"], loc_r["avg_ttft_s"]]
    clo_vals = [clo_r["avg_latency_s"], clo_r["median_latency_s"], clo_r["avg_ttft_s"]]
    x2 = range(len(metrics_names))
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    b1 = ax.bar([i - w / 2 for i in x2], loc_vals, width=w, label="Локальная", color=COLOR_LOC)
    b2 = ax.bar([i + w / 2 for i in x2], clo_vals, width=w, label="Облачная", color=COLOR_CLO)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f} с", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=9)
    ax.set_xticks(list(x2))
    ax.set_xticklabels(metrics_names)
    ax.set_ylim(0, max(loc_vals + clo_vals) * 1.25)
    ax.set_ylabel("Время, с")
    ax.set_title("Сравнение временных характеристик ответа (с)")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(os.path.join(charts_dir, "latency_distribution.png"), dpi=160)
    plt.close()

    # --- График 3: Скорость генерации (токен/с) ---
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    labels_p = ["Локальная", "Облачная"]
    speeds = [loc_r["avg_tokens_per_sec"], clo_r["avg_tokens_per_sec"]]
    bars = ax.bar(labels_p, speeds, width=0.45, color=[COLOR_LOC, COLOR_CLO])
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f} токен/с", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", xytext=(0, 4), textcoords="offset points", fontsize=10)
    ax.set_ylim(0, max(speeds) * 1.22)
    ax.set_ylabel("Токенов в секунду")
    ax.set_title("Эффективная скорость генерации")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(os.path.join(charts_dir, "speed_comparison.png"), dpi=160)
    plt.close()

    # --- График 4: Расчётная стоимость (коммерческий аналог) для 1 000 и 100 000 запросов ---
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    loads = ["1 000 запросов", "100 000 запросов"]
    costs_cloud = [clo_r["cost_1k_req_usd"], clo_r["cost_100k_req_usd"]]
    bars = ax.bar(loads, costs_cloud, width=0.42, color=COLOR_CLO)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"${h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", xytext=(0, 4), textcoords="offset points", fontsize=10)
    ax.set_ylim(0, max(costs_cloud) * 1.22)
    ax.set_ylabel("Расчётная стоимость API, $")
    ax.set_title("Оценка стоимости облачного API (по тарифу платного аналога)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(os.path.join(charts_dir, "cost_vs_quality.png"), dpi=160)
    plt.close()

    print(f"Сводка: {summary_path}")
    print(f"Excel-книга: {xlsx_path}")
    print(f"Графики: {charts_dir}")


if __name__ == "__main__":
    analyze_results()
