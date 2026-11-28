"""Reproduce the measured two-teacher run and keep all irreplaceable outputs on Drive."""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys


DRIVE = Path("/content/drive")
PROJECT = DRIVE / "MyDrive/avito_ml_2026"
LOCAL = Path("/content/avito_ml_2026")
REPO = Path("/content/avito-public-aeb69b77")
ORIGINAL = PROJECT / "runs/baseline_opus_aeb69b77/compact"
OUTPUT = PROJECT / "runs/distilled_pair_20261126"
SCRIPTS = Path(__file__).resolve().parent
PARENT = ORIGINAL / "runs/checkpoints/w5_e10_base_s951.pt"


def logged(command, name, env=None):
    print(f"Starting {name}", flush=True)
    with (OUTPUT / f"{name}.log").open("a", buffering=1) as log:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            cwd=REPO if env else None,
        ) as proc:
            for line in proc.stdout:
                log.write(line)
                print(line.rstrip(), flush=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_data():
    source = PROJECT / "archives/competition.zip"
    LOCAL.mkdir(parents=True, exist_ok=True)
    archive = LOCAL / source.name
    if not archive.exists():
        tmp = archive.with_suffix(".incoming")
        shutil.copyfile(source, tmp)
        if tmp.stat().st_size != source.stat().st_size:
            raise IOError("Incomplete local competition archive")
        tmp.replace(archive)
    spec = importlib.util.spec_from_file_location(
        "project_staging", SCRIPTS.parent / "history/base/avito_ranker/runtime.py"
    )
    staging = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staging)
    staging.stage_data(archive, LOCAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--second-seed", action="store_true")
    parser.add_argument(
        "--stage-only", action="store_true", help="Подготовить архив до обучения W5"
    )
    parser.add_argument(
        "--parent-sha256",
        default="3e1b94c981453d9349151cacf1ba69e1b1ab44016d0c22c336602fa25b8732ed",
    )
    parser.add_argument("--reference-ndcg", type=float, default=0.3941986526842342)
    args = parser.parse_args()
    second = args.second_seed
    if not os.path.ismount(DRIVE):
        raise RuntimeError("Connect the project Google Drive before starting recovery")
    if args.stage_only:
        stage_data()
        return
    if digest(PARENT) != args.parent_sha256:
        raise ValueError("The saved parent is not the measured reference")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    teacher = OUTPUT / "pair_teacher/mean.npy"
    if second:
        import numpy as np

        targets = np.load(teacher, mmap_mode="r", allow_pickle=False)
        if targets.shape != (246745836,) or targets.dtype != np.float32:
            raise ValueError("The archived two-teacher scores differ from the expected layout")
        del targets
    stage_data()
    exploration = OUTPUT / "compact/exploration"
    exploration.mkdir(parents=True, exist_ok=True)
    for name in ("04b_posproxy.txt", "train_prandom.npz"):
        source, target = ORIGINAL / "exploration" / name, exploration / name
        if not target.exists():
            tmp = target.with_suffix(".partial")
            shutil.copyfile(source, tmp)
            if digest(source) != digest(tmp):
                raise IOError(f"Failed to copy {name}")
            tmp.replace(target)
    reproduce = str(SCRIPTS / "reproduce.py")
    for stage in ("setup", "prepare"):
        logged(
            [sys.executable, "-u", reproduce, stage, "--threads", "8", "--outputs", str(OUTPUT)],
            f"s127_{stage}" if second else stage,
        )
    config = LOCAL / "opus_cache_aeb69b77/settings/compact/paths.toml"
    settings = config.read_text().replace(
        "[teachers]", f'[teachers]\npair_compact = "{teacher}"', 1
    )
    pair_config = config.with_name("pair_paths.toml")
    pair_config.write_text(settings)
    env = {
        **os.environ,
        "AVITO_PATHS": str(pair_config),
        "PYTHONPATH": str(REPO),
        "OMP_NUM_THREADS": "4",
        "POLARS_MAX_THREADS": "6",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMBA_NUM_THREADS": "6",
    }
    stages = (
        ("check", "second_student", "export_second", "export_last")
        if second
        else ("check", "light", "export_light", "teacher", "student", "export_student")
    )
    for stage in stages:
        cmd = [
            str(REPO / ".venv/bin/python"),
            "-u",
            str(SCRIPTS / "distilled_pair.py"),
            stage,
            "--parent",
            str(PARENT),
            "--out",
            str(OUTPUT),
            "--parent-sha256",
            args.parent_sha256,
            "--reference-ndcg",
            str(args.reference_ndcg),
        ]
        logged(cmd, f"s127_{stage}" if second else stage, env)
    names = (
        ("kd_full192_pair_s127", "kd_full192_pair_s126_last")
        if second
        else ("kd_light6_s268", "kd_full192_pair_s126")
    )
    for name in names:
        for split in ("val", "test"):
            file = OUTPUT / f"{split}_{name}.parquet"
            print(file, file.stat().st_size, digest(file), flush=True)


if __name__ == "__main__":
    main()
