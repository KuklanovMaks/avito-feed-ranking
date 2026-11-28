"""Two fixed 1500-tree arms: past exposure versus past exposure plus past positives."""

import argparse
import gc
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from metric import ndcg, normalized_labels
from pair_data import (
    COMMON_NAMES,
    EXTRA_NAMES,
    SOURCE_SHA,
    append_features,
    atomic_json,
    identity,
    load_table,
    sha,
    validate_table,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_per_feed import cluster_interval, summary

ARMS = ("exposure_control", "past_positive")


def require_free_gpu():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    active = [
        int(line.strip()) for line in output.splitlines() if line.strip().isdigit()
    ]
    if any(pid != os.getpid() for pid in active):
        raise RuntimeError(f"GPU is occupied by another process: {active}")


def pool(matrix, names, labels=None, groups=None):
    import pandas as pd
    from catboost import Pool

    frame = pd.DataFrame(matrix, columns=names, copy=False)
    frame["candidate_category"] = frame["candidate_category"].astype(np.int32)
    return Pool(
        frame, label=labels, group_id=groups, cat_features=["candidate_category"]
    )


def load_prepared(settings):
    root = Path(settings["run"])
    report = json.loads((root / "prepared.json").read_text())
    tables = {}
    for split, directory in scalar_paths(settings).items():
        table = load_table(directory)
        path = root / "features" / f"{split}.npy"
        if sha(path) != report["features"][split]["sha256"]:
            raise ValueError("Appended feature matrix changed")
        if identity(directory) != settings["scalar_identity"][split]:
            raise ValueError("Original read-only scalar table changed")
        table["augmented"] = np.load(path, mmap_mode="r", allow_pickle=False)
        tables[split] = table
    return tables, report


def scalar_paths(settings):
    base = Path(settings["common_run"])
    return {"train": base / "feeds_100000/scalars", "val": base / "validation_scalars"}


def prepare(settings):
    from item_target_stats.contract import PositiveIndex, load_exposure

    root, cache = Path(settings["run"]), Path(settings["cache"])
    tables, manifests = {}, {}
    for split, directory in scalar_paths(settings).items():
        if identity(directory) != settings["scalar_identity"][split]:
            raise ValueError("Input scalar identity changed before preparation")
        tables[split] = load_table(directory)
        manifests[split] = validate_table(tables[split], directory, cache, split)
    if np.intersect1d(
        tables["train"]["groups"]["feed_id"], tables["val"]["groups"]["feed_id"]
    ).size:
        raise ValueError("Train and validation feed IDs overlap")
    if manifests["train"]["fingerprint"] == manifests["val"]["fingerprint"]:
        raise ValueError("Training and validation source fingerprints match")
    exposure = load_exposure(
        settings["source"], settings["exposure_index"], cache / "train"
    )
    index = PositiveIndex(settings["positive_index"], exposure, cache / "train")
    if (
        index.manifest_sha256 != settings["positive_manifest_sha256"]
        or exposure.manifest_sha256 != settings["exposure_manifest_sha256"]
    ):
        raise ValueError("Pinned past-count index changed")
    folder = root / "features"
    folder.mkdir(exist_ok=True)
    needed = sum(len(table["y"]) * 4 * 36 for table in tables.values()) + 1024**3
    if shutil.disk_usage(folder).free < needed:
        raise OSError(
            "Insufficient disk for bounded appended matrices and 1 GiB reserve"
        )
    features = {}
    for split, table in tables.items():
        features[split] = append_features(
            table,
            index,
            split,
            folder / f"{split}.npy",
            settings["scalar_identity"][split],
        )
        if (
            identity(scalar_paths(settings)[split])
            != settings["scalar_identity"][split]
        ):
            raise ValueError("Original scalar input changed during append")
    atomic_json(
        root / "prepared.json",
        {
            "status": "complete",
            "features": features,
            "train_cache_fingerprint": manifests["train"]["fingerprint"],
            "val_cache_fingerprint": manifests["val"]["fingerprint"],
            "positive_manifest_sha256": index.manifest_sha256,
            "exposure_manifest_sha256": exposure.manifest_sha256,
            "alpha": index.manifest["alpha"],
            "temporal_contract": index.manifest["semantics"],
        },
    )


def fixed_parameters(directory, threads):
    return {
        "loss_function": "QuerySoftMax",
        "iterations": 1500,
        "depth": 7,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "task_type": "GPU",
        "devices": "0",
        "gpu_ram_part": 0.75,
        "one_hot_max_size": 54,
        "border_count": 128,
        "thread_count": threads,
        "verbose": 100,
        "metric_period": 100,
        "train_dir": str(directory / "training"),
        "save_snapshot": True,
        "snapshot_interval": 120,
        "snapshot_file": str(directory / "training.snapshot"),
        "use_best_model": False,
    }


def train_arm(settings, arm):
    import psutil
    from catboost import CatBoostRanker

    started = time.monotonic()
    tables, provenance = load_prepared(settings)
    train, val = tables["train"], tables["val"]
    columns = 34 if arm == ARMS[0] else 36
    names = (COMMON_NAMES + EXTRA_NAMES)[:columns]
    directory = Path(settings["run"]) / arm
    directory.mkdir(exist_ok=True)
    required = 2 * len(train["y"]) * columns * 4 + len(train["y"]) * 32 + 2 * 1024**3
    if psutil.virtual_memory().available < required:
        raise MemoryError(
            f"Need at least {required / 1024**3:.2f} GiB available host RAM for Pool"
        )
    labels = normalized_labels(train["y"], train["groups"]["offsets"])
    group_ids = np.repeat(
        train["groups"]["feed_id"], train["groups"]["candidate_count"]
    )
    train_pool = pool(train["augmented"][:, :columns], names, labels, group_ids)
    del labels, group_ids
    gc.collect()
    require_free_gpu()
    parameters = fixed_parameters(directory, settings["threads"])
    atomic_json(
        directory / "fit_recipe.json",
        {
            "parameters": parameters,
            "features": names,
            "target": "binary_y / positive_count in the same complete feed",
            "fresh_model": True,
            "eval_set": None,
            "early_stopping": False,
            "prepared_sha256": sha(Path(settings["run"]) / "prepared.json"),
        },
    )
    model = CatBoostRanker(**parameters)
    fit_started = time.monotonic()
    model.fit(train_pool)
    fit_seconds = time.monotonic() - fit_started
    if model.tree_count_ != 1500:
        raise ValueError("The arm did not finish the fixed 1500-tree budget")
    model.save_model(directory / "model.cbm")
    del train_pool
    gc.collect()
    scores = np.empty(len(val["y"]), dtype=np.float64)
    for start in range(0, len(scores), 250_000):
        stop = min(start + 250_000, len(scores))
        scores[start:stop] = model.predict(
            pool(val["augmented"][start:stop, :columns], names),
            thread_count=settings["threads"],
        )
    metrics = ndcg(scores, val["y"], val["groups"]["offsets"])
    records = {key: value for key, value in val["groups"].items() if key != "offsets"}
    np.savez_compressed(
        directory / "validation_per_feed.npz", **records, ndcg_original=metrics
    )
    np.save(directory / "validation_scores.npy", scores, allow_pickle=False)
    chosen = np.sort(np.random.default_rng(43).choice(100_000, 4096, replace=False))
    offsets = train["groups"]["offsets"]
    rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in chosen])
    train_scores = model.predict(
        pool(train["augmented"][rows, :columns], names),
        thread_count=settings["threads"],
    )
    training_metric = ndcg(
        train_scores, train["y"][rows], np.r_[0, np.cumsum(np.diff(offsets)[chosen])]
    )
    importance = model.get_feature_importance(type="PredictionValuesChange")
    report = {
        "status": "complete",
        "arm": arm,
        "source_digest": SOURCE_SHA,
        "versions": settings["versions"],
        "iterations": int(model.tree_count_),
        "train_feeds": 100_000,
        "train_rows": len(train["y"]),
        "validation_feeds": len(metrics),
        "validation_full_ndcg": float(metrics.mean()),
        "descriptive_train_subset_ndcg": float(training_metric.mean()),
        "train_subset_feeds": len(chosen),
        "fit_seconds": fit_seconds,
        "total_seconds": time.monotonic() - started,
        "features": names,
        "feature_importance_prediction_values_change": sorted(
            [
                {"feature": name, "importance": float(value)}
                for name, value in zip(names, importance, strict=True)
            ],
            key=lambda row: -row["importance"],
        ),
        "model_sha256": sha(directory / "model.cbm"),
        "per_feed_sha256": sha(directory / "validation_per_feed.npz"),
        "scores_sha256": sha(directory / "validation_scores.npy"),
        "input_provenance": provenance,
        "interpretation": "Fixed scalar diagnostic. Both arms have N/seen/global-prior-availability from the same cutoff. The treatment adds only logP and posterior logit lift, derived from full-train past labels including feeds outside the 100k fitting subset. Fullval labels enter evaluation only. No final recipe or sampling policy selected.",
    }
    atomic_json(directory / "report.json", report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("status", "arm", "validation_full_ndcg", "fit_seconds")
            }
        ),
        flush=True,
    )


def paired_report(settings):
    records = []
    for arm in ARMS:
        with np.load(
            Path(settings["run"]) / arm / "validation_per_feed.npz", allow_pickle=False
        ) as values:
            record = {key: values[key] for key in values.files}
        order = np.argsort(record["feed_id"])
        records.append({key: value[order] for key, value in record.items()})
    a, b = records
    for key in a.keys() - {"ndcg_original"}:
        np.testing.assert_array_equal(a[key], b[key])
    delta = b["ndcg_original"] - a["ndcg_original"]
    clusters, interval = cluster_interval(delta, a["user_id"], 2000, 42)
    return {
        "status": "complete",
        "comparison": "past_positive minus exposure_control",
        "full_validation": summary(
            a["ndcg_original"], b["ndcg_original"], np.ones(len(delta), dtype=bool)
        ),
        "paired_user_cluster_bootstrap": {
            "clusters": clusters,
            "repetitions": 2000,
            "seed": 42,
            "descriptive_95_percent_interval": interval,
        },
        "limitation": "Conditional on one fixed matched training pair and reused validation. Bootstrap does not include GPU training randomness or adaptive research selection. Treatment adds full-train historical labels beyond the 100k fitting subset; availability is matched in both arms. A gain is predictive evidence for this past-label feature pair, not proof of stable relevance or causal debiasing.",
    }


def mirror_outputs(settings):
    if not settings.get("mirror"):
        return
    root, mirror = Path(settings["run"]), Path(settings["mirror"])
    for path in root.rglob("*"):
        if (
            not path.is_file()
            or "features" in path.relative_to(root).parts
            or path.suffix not in (".json", ".npz", ".cbm", ".snapshot", ".npy")
        ):
            continue
        destination = mirror / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(path, temporary)
        if sha(temporary) != sha(path):
            raise ValueError("Persistent mirror checksum mismatch")
        os.replace(temporary, destination)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("prepare", *ARMS), help=argparse.SUPPRESS)
    parser.add_argument(
        "--source", type=Path, default=Path("/content/avito_ranker_unified_signals_src")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("/content/avito_ranker_cache_v2")
    )
    parser.add_argument(
        "--common-run", type=Path, default=Path("/content/runs/catboost_common_v1")
    )
    parser.add_argument("--exposure-index", type=Path)
    parser.add_argument("--positive-index", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--mirror", type=Path)
    parser.add_argument("--budget-minutes", type=float, default=40)
    args = parser.parse_args()
    if not args.worker:
        if (
            args.run is None
            or args.positive_index is None
            or args.exposure_index is None
            or not 0 < args.budget_minutes <= 40
        ):
            parser.error(
                "Supply run, positive-index, exposure-index and a budget in (0,40] minutes"
            )
        outputs = [args.run] + ([args.mirror] if args.mirror else [])
        protected = [
            args.common_run,
            args.cache,
            args.source,
            args.exposure_index,
            args.positive_index,
        ]
        for output in outputs:
            for source in protected:
                if output.resolve().is_relative_to(
                    source.resolve()
                ) or source.resolve().is_relative_to(output.resolve()):
                    parser.error(
                        "Output directories must be separate from immutable input directories"
                    )
        if args.mirror and (
            args.run.resolve().is_relative_to(args.mirror.resolve())
            or args.mirror.resolve().is_relative_to(args.run.resolve())
        ):
            parser.error("Local run and persistent mirror must not contain each other")
    return args


def campaign_settings(args):
    from item_target_stats.contract import source_digest

    settings = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("worker", "phase")
    }
    settings["versions"] = {
        name: importlib.metadata.version(name)
        for name in ("catboost", "numpy", "pandas")
    }
    if (
        settings["versions"]["catboost"] != "1.2.8"
        or source_digest(args.source) != SOURCE_SHA
    ):
        raise ValueError("Require CatBoost1.2.8 and frozen unified source")
    base = args.common_run / "feeds_100000"
    original = json.loads((base / "report.json").read_text())
    base_recipe = json.loads((base / "fit_recipe.json").read_text())["parameters"]
    expected = fixed_parameters(base, base_recipe["thread_count"])
    if (
        original["status"] != "complete"
        or original["train_feeds"] != 100_000
        or original["feature_set"] != "common"
        or original["features"] != 31
        or original["iterations"] != 1500
        or original["source_digest"] != SOURCE_SHA
        or original["versions"]["catboost"] != "1.2.8"
    ):
        raise ValueError("Require the completed common31 baseline on100000 feeds")
    for key, value in expected.items():
        if key not in ("train_dir", "snapshot_file") and base_recipe.get(key) != value:
            raise ValueError(f"Original baseline recipe mismatch: {key}")
    if original["model_sha256"] != sha(base / "model.cbm") or original[
        "per_feed_sha256"
    ] != sha(base / "validation_per_feed.npz"):
        raise ValueError("Original baseline artifacts changed")
    settings.update(
        threads=base_recipe["thread_count"],
        source_digest=SOURCE_SHA,
        scalar_identity={
            split: identity(path) for split, path in scalar_paths(settings).items()
        },
        common_report_sha256=sha(base / "report.json"),
        exposure_manifest_sha256=sha(args.exposure_index / "manifest.json"),
        positive_manifest_sha256=sha(args.positive_index / "manifest.json"),
        cache_manifests={
            split: sha(args.cache / split / "manifest.json")
            for split in ("train", "val")
        },
        helpers={
            str(path.relative_to(Path(__file__).resolve().parents[1])): sha(path)
            for path in helper_paths()
        },
    )
    return settings


def helper_paths():
    root = Path(__file__).resolve().parents[1]
    return [
        *sorted(Path(__file__).parent.glob("*.py")),
        root / "compare_per_feed.py",
        root / "item_target_stats/contract.py",
    ]


def verify_runtime(settings):
    from item_target_stats.contract import source_digest

    root = Path(__file__).resolve().parents[1]
    if source_digest(settings["source"]) != SOURCE_SHA:
        raise ValueError("Frozen source changed")
    for name, expected in settings["helpers"].items():
        if sha(root / name) != expected:
            raise ValueError(f"Helper changed: {name}")
    for name, expected in settings["versions"].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"Dependency changed: {name}")


def main():
    args = arguments()
    if args.worker:
        settings = json.loads(args.worker.read_text())
        verify_runtime(settings)
        try:
            prepare(settings) if args.phase == "prepare" else train_arm(
                settings, args.phase
            )
        except Exception as error:
            atomic_json(
                Path(settings["run"]) / f"{args.phase}_failure.json",
                {"error_type": type(error).__name__, "error": str(error)},
            )
            raise
        return
    started = time.monotonic()
    settings = campaign_settings(args)
    root = args.run
    recipe = root / "campaign_recipe.json"
    if recipe.exists():
        old = json.loads(recipe.read_text())
        old["budget_minutes"] = settings["budget_minutes"]
        if old != settings:
            raise ValueError("Pinned campaign changed; use a new run directory")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError("Nonempty output lacks this campaign recipe")
    atomic_json(recipe, settings)
    status = "complete"
    completed = []
    for phase in ("prepare", *ARMS):
        marker = root / (
            "prepared.json" if phase == "prepare" else f"{phase}/report.json"
        )
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["status"] != "complete":
                raise ValueError("Existing stage report is incomplete")
            if phase == "prepare":
                load_prepared(settings)
            elif (
                saved["model_sha256"] != sha(root / phase / "model.cbm")
                or saved["per_feed_sha256"]
                != sha(root / phase / "validation_per_feed.npz")
                or saved["scores_sha256"] != sha(root / phase / "validation_scores.npy")
            ):
                raise ValueError("Completed arm artifact changed")
            completed.append(phase)
            continue
        remaining = 60 * args.budget_minutes - (time.monotonic() - started)
        if remaining <= 0:
            status = "budget_exhausted"
            break
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(recipe.resolve()),
                    "--phase",
                    phase,
                ],
                check=True,
                timeout=remaining,
            )
        except subprocess.TimeoutExpired:
            status = f"time_budget_reached_during_{phase}"
            break
        except subprocess.CalledProcessError as error:
            status = f"failed_{phase}_exit_{error.returncode}"
            break
        completed.append(phase)
        mirror_outputs(settings)
    if all(arm in completed for arm in ARMS):
        atomic_json(root / "paired_report.json", paired_report(settings))
    atomic_json(
        root / "campaign_report.json",
        {
            "status": status,
            "completed": completed,
            "elapsed_seconds": time.monotonic() - started,
            "budget_minutes": args.budget_minutes,
            "incomplete_models_not_compared": True,
            "automatic_expansion_or_tuning": False,
        },
    )
    mirror_outputs(settings)
    print(json.dumps({"status": status, "completed": completed}), flush=True)
    if status.startswith("failed"):
        raise RuntimeError(status)


if __name__ == "__main__":
    main()
