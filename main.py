import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from providers import (
    get_local_client,
    get_cloud_client,
    get_models,
    check_connection,
    system_snapshot,
    LocalServerContext,
)
from benchmark import run_benchmark, run_repeats
from metrics import analyze_results
from summary_doc import build_report
from benchmark import retry_failed


def main():
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №6")
    print("Сравнение локальной (Qwen2.5-14B CUDA) и облачной (OpenRouter)")
    print("=" * 60)
    print("\nДоступные действия:")
    print("  [1] Проверить подключение (автозапуск CUDA + OpenRouter) и ресурсы")
    print("  [2] Запустить основной бенчмарк (20 тестов)")
    print("  [3] Запустить повторные измерения (5 тестов x 3 прогона)")
    print("  [4] Посчитать сводные метрики, стоимость и построить графики")
    print("  [5] ПОЛНЫЙ ЦИКЛ (2 + 3 + 4 + сводка Word)")
    print("  [6] Создать краткую сводку Word из результатов")
    print("  [7] Повторить только сбойные облачные замеры (отдельный журнал)")
    print("  [0] Выход")

    choice = sys.argv[1].strip() if len(sys.argv) > 1 else input("\nВыберите действие: ").strip()

    if choice == "1":
        with LocalServerContext():
            models = get_models()
            print("\n--- Проверка подключений ---")
            check_connection(get_local_client(), models["local"], "Локальной моделью")
            check_connection(get_cloud_client(), models["cloud"], "Облачной моделью (OpenRouter)")
            print("\n--- Ресурсы системы ---")
            for k, v in system_snapshot().items():
                print(f"  {k}: {v}")
    elif choice == "2":
        run_benchmark()
    elif choice == "3":
        run_repeats()
    elif choice == "4":
        analyze_results()
    elif choice == "5":
        run_benchmark()
        run_repeats()
        analyze_results()
        build_report()
    elif choice == "6":
        build_report()
    elif choice == "7":
        retry_failed()
    elif choice == "0":
        sys.exit(0)
    else:
        print("Неизвестная команда.")


if __name__ == "__main__" and sys.argv[1:] == ["--check"]:
    from check_results import save_report
    save_report(6)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
