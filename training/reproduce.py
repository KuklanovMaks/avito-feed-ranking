"""Подготовка данных, обучение W5 и адаптация на пользовательских фолдах."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from functools import partial
from pathlib import Path

COMMIT = "aeb69b77d3c23fc5ce05d126a0899a65fe4e7027"
URL = "https://github.com/hivaze/avito-personal-ranking-2026.git"
ENTRY = Path(__file__).resolve()
MEMBER_RUNNER = ENTRY.with_name("resumable_member.py")
BASE_MEMBER = "w5_e10_base_s951"
PROJECT = Path("/content/drive/MyDrive/avito_ml_2026")
WORK = Path("/content/avito_ml_2026")


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "stage",
        choices=[
            "preflight",
            "setup",
            "prepare",
            "fit",
            "adapt",
            "single",
            "students",
            "ensemble",
        ],
    )
    parser.add_argument("--profile", choices=["compact", "full"], default="compact")
    parser.add_argument("--checkout", type=Path, default=Path("/content/avito-public-aeb69b77"))
    parser.add_argument("--data", type=Path, default=WORK / "competition")
    parser.add_argument("--cache", type=Path, default=WORK / "opus_cache_aeb69b77")
    parser.add_argument("--outputs", type=Path, default=PROJECT / "runs" / "baseline_opus_aeb69b77")
    parser.add_argument("--threads", type=int, default=12)
    return parser.parse_args()


def gpu_free_gib():
    if not shutil.which("nvidia-smi"):
        return None
    query = subprocess.run(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return float(query.stdout.strip()) / 1024 if query.returncode == 0 else None


def checkout(repo):
    if not repo.exists():
        subprocess.run(["git", "clone", "--no-checkout", URL, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", COMMIT], check=True)
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD"], check=False)
    if sha != COMMIT or changed.returncode:
        raise ValueError(f"Expected unmodified upstream {COMMIT} at {repo}")


def setup(repo):
    checkout(repo)
    uv = ["uv"]
    if not shutil.which(uv[0]):
        subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
        uv = [sys.executable, "-m", "uv"]
    subprocess.run(
        [*uv, "sync", "--locked", "--no-default-groups", "--python", "3.12"],
        cwd=repo,
        check=True,
    )


def configure(args):
    repo = args.checkout
    cfg = args.cache / "settings" / args.profile
    recipes = cfg / "recipes"
    recipes.mkdir(parents=True, exist_ok=True)
    source = repo / "configs" / "recipes"
    for file in source.glob("*.toml"):
        body = file.read_text(encoding="utf-8")
        if args.profile == "compact" and file.name.startswith("model_"):
            body = (
                "\n".join(line for line in body.splitlines() if '{ file = "pre2_' not in line)
                + "\n"
            )
        (recipes / file.name).write_text(body, encoding="utf-8")

    # The upstream table is made entirely of string paths. Preserve every
    # score template, including its {key}, when relocating the artifact tree.
    upstream = (repo / "configs" / "paths.toml").read_text(encoding="utf-8")
    for old, new in (
        ('root = ".."', "root = " + json.dumps(str(repo), ensure_ascii=False)),
        ('"configs/recipes"', json.dumps(str(recipes), ensure_ascii=False)),
        ('"artifacts/data/raw"', json.dumps(str(args.data), ensure_ascii=False)),
        (
            '"artifacts/data/competition"',
            json.dumps(str(args.data), ensure_ascii=False),
        ),
    ):
        upstream = upstream.replace(old, new)
    for name in ("runs", "submissions", "exploration", "teachers"):
        prefix = json.dumps((args.outputs / name).as_posix(), ensure_ascii=False)[:-1]
        upstream = upstream.replace(f'"artifacts/{name}', prefix)
    prefix = json.dumps(args.cache.as_posix() + "/", ensure_ascii=False)[:-1]
    upstream = upstream.replace('"artifacts/', prefix)
    file = cfg / "paths.toml"
    if args.stage == "students":
        teacher = args.outputs / "teachers" / "pair_compact" / "mean.npy"
        target = json.dumps(str(teacher), ensure_ascii=False)
        upstream = upstream.replace("[teachers]", f"[teachers]\npair_compact = {target}", 1)
        file = cfg / "pair_paths.toml"
    file.write_text(upstream, encoding="utf-8")
    os.environ["AVITO_PATHS"] = str(file)
    os.environ["PYTHONPATH"] = str(repo)
    sys.path.insert(0, str(repo))
    for key in (
        "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[key] = str(args.threads)
    return recipes


def confirm_dataset(data, cache, outputs):
    """Keep stage markers and persistent checkpoints tied to one dataset layout."""
    digest = hashlib.sha256()
    for split, count in (("train", 512), ("val", 64), ("test", 64)):
        root = data / split
        shards = sorted((root / "impressions").glob("part-*.parquet"))
        if len(shards) != count:
            raise ValueError(f"{split}: expected {count} competition shards; found {len(shards)}")
        files = [*shards, root / "item_embeddings" / "data.memmap"]
        digest.update((root / "item_embeddings" / "data.meta").read_bytes())
        for file in files:
            digest.update(f"{file.relative_to(data).as_posix()} {file.stat().st_size}\n".encode())
    signature = digest.hexdigest()
    for root in (cache, outputs):
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "input_layout.sha256"
        if marker.exists() and marker.read_text().strip() != signature:
            raise ValueError(
                f"Different competition data layout in {root}; use a separate directory"
            )
        if not marker.exists():
            marker.write_text(signature, encoding="ascii")


def compact_extras():
    from avito_ranker.features.names import FINETUNE_EXTRAS
    from avito_ranker.features.store import save_inputs
    from avito_ranker.paths import path

    from avito_ranker.features import (
        covisitation,
        feed_context,
        finetune_extras,
        item_counts,
    )

    tables = item_counts.load_count_tables()
    covis = covisitation.build_eval(("val", "test"))
    for split in ("val", "test"):
        base = feed_context.base_similarity(split)
        columns = {"centrality": base["centrality"]}
        columns.update(finetune_extras.count_columns(split, tables))
        columns.update(finetune_extras.covisitation_columns(split, covis[split]))
        columns.update(finetune_extras.history_matches(split))
        columns.update(feed_context.build_neighbours(split, base))
        wanted = {name: columns[name] for name in FINETUNE_EXTRAS if not name.startswith("pre_")}
        save_inputs(path("data.feature_cache"), split, wanted)


def prepare(args, run):
    from avito_ranker.paths import path

    markers = args.cache / "prepared"
    markers.mkdir(parents=True, exist_ok=True)

    def stage(name, action):
        marker = markers / name
        if not marker.exists():
            action()
            marker.touch()

    stage("flat", lambda: run("01_flatten.py", "--threads", args.threads))
    for family in ("counts", "covisitation", "context", "exposure"):
        stage(
            family,
            partial(run, "02_build_features.py", family, "--threads", args.threads),
        )
    if not path("exploration.probability").is_file():
        fit = [] if path("exploration.position_proxy").exists() else ["--refit-proxy"]
        run("02_build_features.py", "exploration", "--threads", args.threads, *fit)
    if args.profile == "compact":
        stage("compact_extras", compact_extras)
        return
    stage(
        "trajectory_corpus",
        lambda: run("03_train_encoder.py", "corpus", "--threads", args.threads),
    )
    for corpus in ("all", "no_test", "window1", "window2", "window3"):
        for variant in ("id64", "id128_bias"):
            name = f"{corpus}_{variant}"
            if not path("encoder.checkpoints." + name).is_file():
                run("03_train_encoder.py", "train", name, "--threads", args.threads)
            stage(
                "scores_" + name,
                partial(run, "03_train_encoder.py", "score", name, "--threads", args.threads),
            )
    stage(
        "full_extras",
        lambda: run("02_build_features.py", "encoder", "extras", "--threads", args.threads),
    )


def archived_fold_trainer(train_fold, directory, parent_sha, extras):
    """Save the exact EMA models used for prediction; recover completed folds."""
    from dataclasses import asdict

    from avito_ranker.model import build_ranker, read_checkpoint, save_checkpoint

    directory.mkdir(parents=True, exist_ok=True)

    def train_or_load(checkpoint, val, training_feeds, seed, recipe):
        file = directory / f"seed_{seed}.pt"
        provenance = {
            "base_sha256": parent_sha,
            "seed": seed,
            "recipe": asdict(recipe),
            "finetune_extras": extras,
            "training_indices_sha256": hashlib.sha256(
                training_feeds.astype("<i8").tobytes()
            ).hexdigest(),
        }
        if file.is_file():
            saved = read_checkpoint(file)
            if saved.info != provenance:
                raise ValueError(f"Fine-tune checkpoint provenance changed: {file}")
            return build_ranker(saved).to(val.device)
        model = train_fold(checkpoint, val, training_feeds, seed, recipe)
        temp = file.with_suffix(".partial")
        save_checkpoint(temp, model, **provenance)
        temp.replace(file)
        return model

    return train_or_load


def adapted_predictions(checkpoint_file, name, profile):
    from unittest.mock import patch

    from avito_ranker.features.names import FINETUNE_EXTRAS
    from avito_ranker.paths import path
    from avito_ranker.training.finetune import (
        finetune,
        load_finetune_recipe,
        load_finetune_splits,
        train_fold_model,
    )
    from avito_ranker.training.predict import save_scores

    from avito_ranker.model import read_checkpoint

    recipe = load_finetune_recipe()
    folder = path("outputs.runs") / "predictions"
    targets = [
        folder / f"nn_{name}_{recipe.file_tag}_{suffix}.npy" for suffix in ("val_oof", "test")
    ]
    if all(target.exists() for target in targets):
        return
    extras = [f for f in FINETUNE_EXTRAS if profile == "full" or not f.startswith("pre_")]
    ckpt = read_checkpoint(checkpoint_file)
    val, test = load_finetune_splits(ckpt.config.view, "cuda:0", extras=extras)
    logfile = path("outputs.runs") / "logs" / f"{name}_{recipe.file_tag}_ft.log"
    with logfile.open("a", encoding="utf-8") as handle:

        def log(line):
            print(line, flush=True)
            print(line, file=handle, flush=True)

        log(f"extra features ({len(extras)}): {extras}")
        directory = checkpoint_file.parent / f"{name}_{recipe.file_tag}"
        archive = archived_fold_trainer(
            train_fold_model,
            directory,
            hashlib.sha256(checkpoint_file.read_bytes()).hexdigest(),
            extras,
        )
        with patch("avito_ranker.training.finetune.train_fold_model", archive):
            result = finetune(ckpt, val, test, recipe, log)
    for file, scores in zip(targets, (result.val_scores, result.test_scores)):
        tmp = file.with_suffix(".partial")
        tmp.unlink(missing_ok=True)
        save_scores(tmp, scores)
        tmp.replace(file)


def member(recipe, name, run, profile, adapt):
    import torch
    from avito_ranker.paths import path

    out = path("outputs.runs")
    ckpt = out / "checkpoints" / f"{name}.pt"
    run(
        MEMBER_RUNNER,
        recipe,
        "--seed",
        name.rsplit("_s", 1)[1],
        "--member",
        name,
        "--out-dir",
        out,
    )
    if adapt:
        adapted_predictions(ckpt, name, profile)
        torch.cuda.empty_cache()
    return ckpt


def rebuild_teachers(recipes, run, profile):
    from avito_ranker.paths import path

    groups = []
    for recipe_name, tag in (
        ("teacher_hard_label", "full"),
        ("teacher_hard_label_popularity_light", "light"),
    ):
        recipe = recipes / f"{recipe_name}.toml"
        names = tomllib.loads(recipe.read_text())["record"]["members"]
        checkpoints = [member(recipe, name, run, profile, adapt=False) for name in names]
        dump = path("teachers.dumps") / f"{tag}.npy"
        if not (dump.is_file() and dump.with_suffix(".n").is_file()):
            temp = dump.with_name(f"{tag}_partial.npy")
            temp.unlink(missing_ok=True)
            temp.with_suffix(".n").unlink(missing_ok=True)
            run("05_build_teacher.py", "dump", *checkpoints, "--out-file", temp)
            temp.replace(dump)
            temp.with_suffix(".n").replace(dump.with_suffix(".n"))
        groups.append(f'[[dumps]]\nfile = "{tag}"\nmembers = {json.dumps(names)}')
    for name, selected in (("mean11", groups[:1]), ("mean25", groups)):
        output = path(f"teachers.{name}")
        if not output.exists():
            recipe = recipes / f"{name}_available.toml"
            recipe.write_text(f'name = "{name}"\n' + "\n".join(selected), encoding="utf-8")
            temp = output.with_suffix(".partial.npy")
            temp.unlink(missing_ok=True)
            run("05_build_teacher.py", "average", recipe, "--out-file", temp)
            temp.replace(output)


def assemble(args, names=None, train_only=False):
    import numpy as np
    from avito_ranker.data.flatten import read_flat
    from avito_ranker.ensemble.build import build_ensemble, final_score, pool_members
    from avito_ranker.ensemble.config import load_ensemble_config
    from avito_ranker.ensemble.feeds import load_feed_index
    from avito_ranker.ensemble.submission import write_submission
    from avito_ranker.metrics import ndcg
    from avito_ranker.paths import path

    config = load_ensemble_config(args.checkout / "configs/ensembles/fd16p20_m04_02.toml")
    inputs = path("outputs.runs") / "predictions"
    feeds = {split: load_feed_index(split) for split in ("val", "test")}
    if train_only:
        columns = {s: np.load(inputs / f"nn_{names[0]}_trainonly_{s}.npy") for s in feeds}
        val_columns = {"train_only": columns["val"]}
    elif names:
        branches = {s: pool_members(config, names, s, index, inputs) for s, index in feeds.items()}
    else:
        branches = build_ensemble(config, inputs)
    if not train_only:
        columns = {
            s: final_score(b, feeds[s], config.finetuned_weight).astype("float32")
            for s, b in branches.items()
        }
        val_columns = {
            "train_only": branches["val"].train_only,
            "finetuned_oof": branches["val"].finetuned,
            "combined_oof": columns["val"],
        }
    labels = read_flat("val", "cand_target")
    val = feeds["val"]
    if not all(np.isfinite(s).all() for s in columns.values()):
        raise ValueError("Nonfinite predictions")
    metrics = {
        k: float(ndcg(values, labels, val.offsets, val.sizes)) for k, values in val_columns.items()
    }
    output = path("outputs.submissions")
    output.mkdir(parents=True, exist_ok=True)
    tag = "single" if names else "reconstructed_pick1"
    if train_only:
        tag = "single_train_only"
    file = output / f"{tag}.parquet"
    temp = file.with_suffix(".partial")
    write_submission(columns["test"], temp)
    temp.replace(file)
    metric_file = output / f"{tag}.json"
    pending = metric_file.with_suffix(".partial.json")
    pending.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pending.replace(metric_file)
    print(metrics, file, flush=True)


def train_students(args):
    """Продолжить от базовой сети этого запуска и экспортировать прогнозы трёх моделей."""
    runs = args.outputs / "runs"
    receipt = runs / "resume" / BASE_MEMBER / "completed.json"
    if not receipt.is_file():
        raise FileNotFoundError(
            f"Сначала обучите базовый ранкер командой single. Ожидается {receipt}"
        )
    record = json.loads(receipt.read_text(encoding="utf-8"))
    flags = [
        "--parent",
        str(runs / "checkpoints" / (BASE_MEMBER + ".pt")),
        "--parent-sha256",
        record["sha256"]["checkpoint"],
        "--reference-ndcg",
        str(record["summary"]["val_ndcg"]),
        "--out",
        str(runs / "predictions"),
    ]
    for stage in (
        "check",
        "light",
        "export_light",
        "teacher",
        "student",
        "export_student",
        "second_student",
        "export_second",
    ):
        print(f"distilled_pair.py {stage}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(ENTRY.with_name("distilled_pair.py")),
                stage,
                *flags,
            ],
            cwd=args.checkout,
            check=True,
        )


def main():
    args = arguments()
    args.checkout = args.checkout.resolve()
    args.cache = args.cache.resolve()
    args.data = args.data.resolve()
    args.outputs = args.outputs.resolve() / args.profile
    if args.stage == "preflight":
        for folder in (args.data, args.cache, args.outputs):
            existing = next(p for p in (folder, *folder.parents) if p.exists())
            print(
                f"{folder} | exists={folder.exists()} | volume free {shutil.disk_usage(existing).free / 2**30:.1f} GiB"
            )
        print("Member training: upstream measured 55 GiB free VRAM; feature builders: 43 GB RAM.")
        print(
            "Trajectory mode: corpus 79 GB, individual checkpoints 7–21 GB, training peak observed at 102 GB."
        )
        gpu = gpu_free_gib()
        print(
            "GPU 0 currently unavailable" if gpu is None else f"GPU 0 currently free: {gpu:.1f} GiB"
        )
        if Path("/proc/meminfo").is_file():
            available = next(
                line
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            print(f"Host RAM currently available: {int(available.split()[1]) / 2**20:.1f} GiB")
        return
    if args.stage == "setup":
        setup(args.checkout)
        return
    checkout(args.checkout)
    python = args.checkout / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.executable).absolute() != python.absolute():
        if not python.is_file():
            raise FileNotFoundError("Run 'setup' to create the pinned upstream environment.")
        subprocess.run([str(python), str(ENTRY), *sys.argv[1:]], check=True)
        return
    if not (args.data / "sample_submission.parquet").is_file():
        raise FileNotFoundError(f"Missing extracted competition data under {args.data}")
    if (
        Path("/content").exists()
        and PROJECT in args.outputs.parents
        and not os.path.ismount("/content/drive")
    ):
        raise RuntimeError("Mount Google Drive before writing durable results.")
    confirm_dataset(args.data, args.cache, args.outputs)
    recipes = configure(args)

    def run(script, *flags):
        program = args.checkout / "scripts" / script
        subprocess.run(
            [str(python), "-u", str(program), *map(str, flags)],
            cwd=args.checkout,
            check=True,
        )

    if args.stage == "prepare":
        prepare(args, run)
        return
    if not MEMBER_RUNNER.is_file():
        raise FileNotFoundError(f"Copy the member runner alongside this entry: {MEMBER_RUNNER}")
    if not (args.cache / "prepared" / (args.profile + "_extras")).is_file():
        raise FileNotFoundError(f"Run 'prepare --profile {args.profile}' in this cache first.")
    if args.stage == "students":
        if args.profile != "compact":
            raise ValueError("Две модели-учителя и студенты используют профиль compact.")
        train_students(args)
        return
    gpu = gpu_free_gib()
    minimum = 6 if args.stage == "adapt" else 55
    if gpu is None or gpu < minimum:
        raise RuntimeError(
            f"GPU 0 free VRAM is {gpu} GiB; {args.stage} needs at least {minimum} GiB."
        )
    if args.stage in ("fit", "adapt", "single"):
        name = BASE_MEMBER
        ckpt = args.outputs / "runs" / "checkpoints" / f"{name}.pt"
        if args.stage == "adapt" and not ckpt.is_file():
            raise FileNotFoundError(f"Run fit first. Expected {ckpt}")
        member(
            recipes / "teacher_hard_label.toml",
            name,
            run,
            args.profile,
            adapt=args.stage != "fit",
        )
        assemble(args, [name], train_only=args.stage == "fit")
        return
    rebuild_teachers(recipes, run, args.profile)
    for filename in ("student_wide", "student_wide_t25", "student_popularity_light"):
        recipe = recipes / f"{filename}.toml"
        for name in tomllib.loads(recipe.read_text())["record"]["members"]:
            member(recipe, name, run, args.profile, adapt=True)
    assemble(args)


if __name__ == "__main__":
    main()
