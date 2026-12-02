"""Обучить ранкеры Avito ML Cup на одной GPU из распакованных данных конкурса."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from training import reproduce

STAGES = {
    "setup": "Установить зафиксированное окружение обучения",
    "prepare": "Подготовить ленты, эмбеддинги и признаки",
    "single": "Обучить первый ранкер по кликам, адаптировать и записать его сабмит",
    "students": "Обучить второй ранкер по кликам и двух студентов, экспортировать прогнозы",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Распакованный каталог competition"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/avito"),
        help="Каталог для окружения, кеша и результатов (по умолчанию runs/avito)",
    )
    parser.add_argument("--threads", type=int, default=8, help="Число потоков CPU (по умолчанию 8)")
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Обучить только первый ранкер и получить single.parquet",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать команды и выходные файлы без запуска и записи на диск",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")

    data, root = args.data.resolve(), args.run_dir.resolve()
    outputs = root / "outputs"
    flags = [
        "--data",
        str(data),
        "--cache",
        str(root / "cache"),
        "--checkout",
        str(root / "checkout"),
        "--outputs",
        str(outputs),
        "--profile",
        "compact",
        "--threads",
        str(args.threads),
    ]
    stages = ["setup", "prepare", "single"]
    if not args.base_only:
        stages.append("students")
    commands = [[sys.executable, "-u", str(reproduce.ENTRY), stage, *flags] for stage in stages]

    if args.dry_run:
        for stage, command in zip(stages, commands):
            print(f"{STAGES[stage]}\n  {shlex.join(command)}")
    else:
        if not (data / "sample_submission.parquet").is_file():
            parser.error(f"Укажите распакованный каталог с sample_submission.parquet: {data}")
        if sys.platform != "linux":
            parser.error("Для обучения нужен Linux с NVIDIA GPU. План доступен через --dry-run.")
        gpu = reproduce.gpu_free_gib()
        if gpu is None or gpu < 55:
            parser.error(
                "Для базового ранкера требуется минимум 55 GiB свободной памяти на GPU 0 (nvidia-smi)."
            )
        import fcntl

        root.mkdir(parents=True, exist_ok=True)
        with (root / "train.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(
                    f"В {root} уже выполняется обучение. Для второго запуска выберите свой --run-dir."
                )
            reproduce.confirm_dataset(data, root / "cache", outputs / "compact")
            for stage, command in zip(stages, commands):
                print(STAGES[stage], flush=True)
                subprocess.run(command, check=True)

    print("Сабмит базового ранкера:", outputs / "compact/submissions/single.parquet")
    print("Метрики валидации:", outputs / "compact/submissions/single.json")
    if not args.base_only:
        print("Прогнозы для ансамбля:", outputs / "compact/runs/predictions")


if __name__ == "__main__":
    main()
