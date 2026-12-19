import os
import sys
import time
import json
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from providers import (
    BASE_DIR,
    get_local_client,
    get_cloud_client,
    get_models,
    check_connection,
    system_snapshot,
    environment_info,
    LocalServerContext,
)

load_dotenv(os.path.join(BASE_DIR, ".env"))

SYSTEM_PROMPT = "Ты ассистент инженера информационной безопасности. Отвечай точно, кратко и строго в запрошенном формате."
PRICE_IN = float(os.getenv("PRICE_INPUT_1M", 0.30))
PRICE_OUT = float(os.getenv("PRICE_OUTPUT_1M", 1.20))
CLOUD_DELAY_S = float(os.getenv("CLOUD_DELAY_S", 2.5))
REPEAT_TEST_IDS = ["T01", "T06", "T11", "T15", "T16"]
REPEAT_COUNT = 3


def evaluate(test, text):
    """Автоматическая оценка ответа по рубрике 0–2 балла."""
    if not text:
        return 0

    t_type = test["type"]

    if t_type == "classification":
        low = text.lower().strip()
        pred = (
            "critical" if "critical" in low else
            "suspicious" if "suspicious" in low else
            "normal" if "normal" in low else ""
        )
        return 2 if pred == test.get("expected") else 0

    if t_type == "extraction":
        parsed = None
        try:
            start, end = text.find("{"), text.rfind("}") + 1
            if start != -1 and end > start:
                parsed = json.loads(text[start:end])
        except Exception:
            parsed = None
        if not isinstance(parsed, dict):
            return 0
        expected_fields = test.get("expected_fields", [])
        if expected_fields:
            present = sum(1 for f in expected_fields if f in parsed and parsed[f] not in (None, "", []))
            if present == len(expected_fields):
                return 2
            return 1 if present > 0 else 0
        return 2 if len(parsed) >= 2 else 1

    if t_type == "analysis":
        low = text.lower()
        has_risk = any(w in low for w in ["риск", "угроз", "опасн", "уязвим", "утечк", "перехват", "компрометац"])
        has_action = any(w in low for w in ["действ", "рекоменд", "мер", "отключ", "включ", "огранич", "переход", "использовать", "провер", "изолир", "заблок"])
        return 2 if (has_risk and has_action) else (1 if (has_risk or has_action) else 0)

    if t_type == "code":
        low = text.lower()
        code_markers = ["def ", "return", "import ", "?", "hmac", "re.", "pbkdf2", "resolve", "commonpath", "sqlite3"]
        hits = sum(1 for m in code_markers if m in low)
        return 2 if hits >= 3 else (1 if hits >= 1 else 0)

    return 0


def ask_model(client, model_name, prompt, provider="local", temperature=0.2, use_stream=True, max_retries=3):
    """Запрос с замером TTFT, полной задержки, токенов, скорости и автоповтором при HTTP 429."""
    last_err = None
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        ttft = None
        chunks = []
        in_tokens = None
        out_tokens = None

        try:
            if use_stream:
                try:
                    stream = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=temperature,
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                except Exception as exc:
                    if getattr(exc, "status_code", None) not in (400, 422) or "stream_options" not in str(exc):
                        raise
                    stream = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=temperature,
                        stream=True,
                    )

                for chunk in stream:
                    if getattr(chunk, "usage", None):
                        in_tokens = getattr(chunk.usage, "prompt_tokens", None)
                        out_tokens = getattr(chunk.usage, "completion_tokens", None)
                    if chunk.choices:
                        delta = getattr(chunk.choices[0], "delta", None)
                        piece = getattr(delta, "content", None) if delta else None
                        if piece:
                            if ttft is None:
                                ttft = time.perf_counter() - t0
                            chunks.append(piece)

                total_time = time.perf_counter() - t0
                text = "".join(chunks).strip()
            else:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                )
                total_time = time.perf_counter() - t0
                text = (response.choices[0].message.content or "").strip()
                usage = getattr(response, "usage", None)
                if usage:
                    in_tokens = getattr(usage, "prompt_tokens", None)
                    out_tokens = getattr(usage, "completion_tokens", None)

            if not text:
                raise ValueError("Пустой ответ")
            tps = None
            if out_tokens and total_time > 0:
                gen_time = max(total_time - (ttft or 0.0), 0.001)
                tps = round(out_tokens / gen_time, 2)

            cost = 0.0
            if provider == "cloud" and in_tokens is not None and out_tokens is not None:
                cost = (in_tokens / 1_000_000) * PRICE_IN + (out_tokens / 1_000_000) * PRICE_OUT

            return {
                "text": text,
                "latency_s": round(total_time, 3),
                "ttft_s": round(ttft, 3) if ttft is not None else None,
                "tokens_per_sec": tps,
                "in_tokens": in_tokens,
                "out_tokens": out_tokens,
                "cost_usd": round(cost, 10),
                "error": None,
            }
        except Exception as e:
            status = getattr(e, "status_code", None)
            last_err = f"HTTP {status}" if isinstance(status, int) else type(e).__name__
            if status == 429 and "free-models-per-day" in str(e):
                last_err = "HTTP 429 (daily limit)"
                break
            if status == 429 and attempt < max_retries:
                wait_s = 10 * attempt
                print(f"[429, пауза {wait_s}с]...", end=" ", flush=True)
                time.sleep(wait_s)
                continue
            break

    return {
        "text": None,
        "latency_s": None,
        "ttft_s": None,
        "tokens_per_sec": None,
        "in_tokens": None,
        "out_tokens": None,
        "cost_usd": 0.0,
        "error": last_err,
    }


def save_env_info(results_dir):
    info = environment_info()
    info["experiment_date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    info["system_prompt"] = SYSTEM_PROMPT
    path = os.path.join(results_dir, "env_info.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return path


def _load_tests():
    test_path = os.path.join(BASE_DIR, "data", "test_cases.json")
    with open(test_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _prepare_clients():
    local_client = get_local_client()
    cloud_client = get_cloud_client()
    models = get_models()

    print("=" * 60)
    print("ПРОВЕРКА ОКРУЖЕНИЯ ПЕРЕД ЗАПУСКОМ")
    print("=" * 60)
    if not check_connection(local_client, models["local"], "Локальной моделью"):
        sys.exit(1)
    if not check_connection(cloud_client, models["cloud"], "Облачной моделью (OpenRouter)"):
        print("\nПодсказка: проверьте CLOUD_API_KEY и CLOUD_MODEL в файле .env.")
        sys.exit(1)
    return local_client, cloud_client, models


def run_benchmark():
    with LocalServerContext():
        local_client, cloud_client, models = _prepare_clients()
        tests = _load_tests()
        results_dir = os.path.join(BASE_DIR, "results")
        os.makedirs(results_dir, exist_ok=True)
        save_env_info(results_dir)

        print("\n" + "=" * 60)
        print(f"ОСНОВНОЙ ПРОГОН ({len(tests)} тестов)")
        print("=" * 60)

        results = []
        for test in tests:
            print(f"\n[{test['id']}] {test['type'].upper()}")

            # 1. Локальная
            print("  -> Локальная...", end=" ", flush=True)
            res_loc = ask_model(local_client, models["local"], test["prompt"], provider="local")
            snap = system_snapshot()
            score_loc = evaluate(test, res_loc["text"]) if not res_loc["error"] else 0
            if res_loc["error"]:
                print(f"ОШИБКА: {res_loc['error'][:70]}")
            else:
                print(
                    f"OK ({res_loc['latency_s']}с, TTFT={res_loc['ttft_s']}с, "
                    f"tok/s={res_loc['tokens_per_sec']}, балл={score_loc}/2)"
                )
            results.append({
                "test_id": test["id"],
                "type": test["type"],
                "provider": "local",
                "model": models["local"],
                "run": 1,
                "latency_s": res_loc["latency_s"],
                "ttft_s": res_loc["ttft_s"],
                "tokens_per_sec": res_loc["tokens_per_sec"],
                "in_tokens": res_loc["in_tokens"],
                "out_tokens": res_loc["out_tokens"],
                "cost_usd": 0.0,
                "score": score_loc,
                "ram_used_gb": snap["ram_used_gb"],
                "vram_used_mb": snap["vram_used_mb"],
                "gpu_util_pct": snap["gpu_util_pct"],
                "prompt": test["prompt"],
                "answer": res_loc["text"],
                "error": res_loc["error"],
            })

            # 2. Облачная (Gemini)
            print("  -> Облачная ...", end=" ", flush=True)
            res_clo = ask_model(cloud_client, models["cloud"], test["prompt"], provider="cloud")
            score_clo = evaluate(test, res_clo["text"]) if not res_clo["error"] else 0
            if res_clo["error"]:
                print(f"ОШИБКА: {res_clo['error'][:70]}")
            else:
                print(
                    f"OK ({res_clo['latency_s']}с, TTFT={res_clo['ttft_s']}с, "
                    f"tok/s={res_clo['tokens_per_sec']}, балл={score_clo}/2, cost=${res_clo['cost_usd']})"
                )
            results.append({
                "test_id": test["id"],
                "type": test["type"],
                "provider": "cloud",
                "model": models["cloud"],
                "run": 1,
                "latency_s": res_clo["latency_s"],
                "ttft_s": res_clo["ttft_s"],
                "tokens_per_sec": res_clo["tokens_per_sec"],
                "in_tokens": res_clo["in_tokens"],
                "out_tokens": res_clo["out_tokens"],
                "cost_usd": res_clo["cost_usd"],
                "score": score_clo,
                "ram_used_gb": None,
                "vram_used_mb": None,
                "gpu_util_pct": None,
                "prompt": test["prompt"],
                "answer": res_clo["text"],
                "error": res_clo["error"],
            })

            if CLOUD_DELAY_S > 0:
                time.sleep(CLOUD_DELAY_S)

        out_path = os.path.join(results_dir, "raw_results.csv")
        pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\nРезультаты основного прогона сохранены в {out_path}")


def run_repeats():
    """Этап 4 методички: повторные измерения (5 тестов x 3 запуска)."""
    with LocalServerContext():
        local_client, cloud_client, models = _prepare_clients()
        tests = _load_tests()
        selected = [t for t in tests if t["id"] in REPEAT_TEST_IDS]
        results_dir = os.path.join(BASE_DIR, "results")
        os.makedirs(results_dir, exist_ok=True)

        print("\n" + "=" * 60)
        print(f"ПОВТОРНЫЕ ИЗМЕРЕНИЯ ({len(selected)} тестов x {REPEAT_COUNT} прогона)")
        print("=" * 60)

        rows = []
        for test in selected:
            for run_idx in range(1, REPEAT_COUNT + 1):
                print(f"  [{test['id']}] прогон {run_idx}/{REPEAT_COUNT}...", end=" ", flush=True)
                res_loc = ask_model(local_client, models["local"], test["prompt"], provider="local")
                res_clo = ask_model(cloud_client, models["cloud"], test["prompt"], provider="cloud")
                print(f"local={res_loc['latency_s']}с | cloud={res_clo['latency_s']}с")

                for prov, mdl, res in [
                    ("local", models["local"], res_loc),
                    ("cloud", models["cloud"], res_clo),
                ]:
                    rows.append({
                        "test_id": test["id"],
                        "type": test["type"],
                        "provider": prov,
                        "model": mdl,
                        "run": run_idx,
                        "latency_s": res["latency_s"],
                        "ttft_s": res["ttft_s"],
                        "tokens_per_sec": res["tokens_per_sec"],
                        "in_tokens": res["in_tokens"],
                        "out_tokens": res["out_tokens"],
                        "cost_usd": res["cost_usd"],
                        "score": evaluate(test, res["text"]) if not res["error"] else 0,
                        "answer": res["text"],
                        "error": res["error"],
                    })
                if CLOUD_DELAY_S > 0:
                    time.sleep(CLOUD_DELAY_S)

        out_path = os.path.join(results_dir, "repeats.csv")
        pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\nПовторные измерения сохранены в {out_path}")


def retry_failed():
    """Повтор только сбойных облачных строк, с отдельным журналом."""
    from pathlib import Path
    root = Path(BASE_DIR) / "results"
    old = pd.read_csv(root / "repeats.csv")
    path = root / "retry_log.csv"
    log = pd.read_csv(path).to_dict("records") if path.exists() else []
    tests = {t["id"]: t for t in _load_tests()}
    model = get_models()["cloud"]
    done = {(r["model"], r["test_id"], r["run"]) for r in log if pd.isna(r["error"])}
    client = None
    for row in old.itertuples():
        if row.provider != "cloud" or pd.isna(row.error) or (row.model, row.test_id, row.run) in done:
            continue
        if row.model != model:
            raise ValueError("Нельзя смешивать разные модели")
        client = client or get_cloud_client()
        test = tests[row.test_id]
        result = ask_model(client, model, test["prompt"], provider="cloud")
        log.append(dict(model=model, test_id=row.test_id, run=row.run,
                        date=datetime.now().isoformat(), score=evaluate(test, result["text"]), **result))
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(log).to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(path)
        print(row.test_id, row.run, result["error"] or "OK")
        if result["error"] == "HTTP 429 (daily limit)":
            break
        time.sleep(CLOUD_DELAY_S)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    if mode == "repeats":
        run_repeats()
    elif mode == "all":
        run_benchmark()
        run_repeats()
    else:
        run_benchmark()
