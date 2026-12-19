import os
import sys
import time
import subprocess
import platform
import psutil
import httpx
import requests
from openai import OpenAI
from urllib.parse import urlsplit
from dotenv import load_dotenv

if sys.platform == "win32":
    os.environ["PYTHONUTF8"] = "1"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

MODELS_LAUNCHER = os.getenv("MODELS_LAUNCHER") or os.path.abspath(
    os.path.join(BASE_DIR, "..", "..", "Models", "start_llm.py"))


def get_local_client():
    return OpenAI(
        api_key=os.getenv("LOCAL_API_KEY", "local-llama").strip(),
        base_url=os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:1234/v1").strip(),
        timeout=120.0,
        http_client=httpx.Client(trust_env=False, timeout=120.0),
    )


def get_cloud_client(base_url=None, api_key=None):
    clean_url = (base_url or os.getenv("CLOUD_BASE_URL", "")).strip()
    clean_key = (api_key or os.getenv("CLOUD_API_KEY", "")).strip()

    if not clean_url.startswith("https://") or not clean_key:
        raise ValueError("Укажите CLOUD_BASE_URL (HTTPS) и CLOUD_API_KEY в .env")
    http_proxy = (os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or "").strip()
    if http_proxy:
        http_client = httpx.Client(proxy=http_proxy, timeout=60.0)
    else:
        http_client = httpx.Client(trust_env=False, timeout=60.0)

    return OpenAI(
        max_retries=0,
        api_key=clean_key,
        base_url=clean_url,
        timeout=60.0,
        http_client=http_client,
    )


def get_models():
    return {
        "local": os.getenv("LOCAL_MODEL", "qwen2.5-14b-instruct").strip(),
        "cloud": os.getenv("CLOUD_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free").strip(),
    }


def is_local_server_up():
    base_url = os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:1234/v1").strip().rstrip("/")
    health_url = base_url[:-3] + "/health" if base_url.endswith("/v1") else base_url + "/health"
    try:
        r = requests.get(health_url, timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


class LocalServerContext:
    """Автоматически поднимает автономный llama-server (CUDA), если он ещё не запущен."""

    def __init__(self, model_alias=None, ctx=4096):
        self.model_alias = model_alias or get_models()["local"]
        self.ctx = ctx
        self.proc = None

    def __enter__(self):
        if is_local_server_up():
            print(f"Локальный сервер уже запущен ({os.getenv('LOCAL_BASE_URL')}).")
            return self
        if not os.path.exists(MODELS_LAUNCHER):
            print(f"Скрипт {MODELS_LAUNCHER} не найден — запустите локальный сервер вручную.")
            return self

        print(f"Автозапуск локального CUDA-сервера ({self.model_alias})...")
        self.proc = subprocess.Popen(
            [sys.executable, MODELS_LAUNCHER, self.model_alias, "--port", "1234", "--ctx", str(self.ctx)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for sec in range(60):
            if self.proc.poll() is not None:
                raise RuntimeError("Локальный llama-server завершился с ошибкой при старте.")
            if is_local_server_up():
                print(f"Локальный сервер готов за {sec + 1} с.")
                return self
            time.sleep(1)
        self.__exit__(None, None, None)
        raise TimeoutError("Не дождались готовности локального llama-server за 60 с.")

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None:
            print("Останавливаю локальный llama-server...")
            # Завершаем только свой процесс и его потомков.
            try:
                children = psutil.Process(self.proc.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            for child in children:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def get_gpu_snapshot():
    """Получение загрузки GPU и VRAM через nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_mb": int(parts[1]),
            "vram_total_mb": int(parts[2]),
            "gpu_util_pct": int(parts[3]),
        }
    except Exception:
        return None


def system_snapshot():
    vm = psutil.virtual_memory()
    snap = {
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "ram_used_gb": round((vm.total - vm.available) / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "ram_percent": vm.percent,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "gpu_util_pct": None,
        "gpu_name": None,
    }
    gpu = get_gpu_snapshot()
    if gpu:
        snap.update(gpu)
    return snap


def environment_info():
    import openai
    import pandas

    def endpoint(key):
        url = urlsplit(os.getenv(key, ""))
        return f"{url.scheme}://{url.hostname}" if url.hostname else ""
    gpu = get_gpu_snapshot()
    models = get_models()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "gpu": gpu["gpu_name"] if gpu else "N/A",
        "vram_total_mb": gpu["vram_total_mb"] if gpu else None,
        "local_base_url": endpoint("LOCAL_BASE_URL"),
        "local_model": models["local"],
        "cloud_base_url": endpoint("CLOUD_BASE_URL"),
        "cloud_model": models["cloud"],
        "price_input_1m_usd": float(os.getenv("PRICE_INPUT_1M", 0.30)),
        "price_output_1m_usd": float(os.getenv("PRICE_OUTPUT_1M", 1.20)),
        "libraries": {
            "openai": getattr(openai, "__version__", "unknown"),
            "pandas": getattr(pandas, "__version__", "unknown"),
            "psutil": getattr(psutil, "__version__", "unknown"),
        },
    }


def check_connection(client, model_name, provider_name):
    print(f"  Проверка связи с {provider_name} ({model_name})...", end=" ", flush=True)
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Ответь одним словом: OK"}],
            max_tokens=128,
            temperature=0.0,
        )
        if response.choices and response.choices[0].message.content:
            print("УСПЕШНО")
            return True
        print("ОШИБКА: Пустой ответ")
        return False
    except Exception as e:
        print(f"ОШИБКА\n    Текст: {type(e).__name__}")
        return False
