"""Bounded whole-feed CatBoost diagnostic; separate GPU stages, never a neural feature."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from metric import align_baseline, ndcg, normalized_labels

EXPECTED_SOURCE = "b2a6bde7f96f6a7286371f525090e98604b4e512c6c32f696a3ef2da62b45535"
CATBOOST_VERSION = "1.2.8"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def validate_baseline_report(path, report_path, expected_sources):
    """Accept our two evaluator schemas without accepting an unrelated artifact."""
    path = Path(path)
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    sources = []
    if report.get("checkpoint_data", {}).get("validation") is not None:
        sources.append(report["checkpoint_data"]["validation"])
    if "val_manifest" in report:
        sources.append([item["fingerprint"] for item in report["val_manifest"]])
    if not sources or any(value != expected_sources for value in sources):
        raise ValueError(
            "Baseline and diagnostic validation source fingerprints differ"
        )
    recorded = []
    if "per_feed_arrays" in report:
        artifact = report["per_feed_arrays"]
        if Path(artifact["file"]).name != path.name:
            raise ValueError("Baseline per_feed_arrays names another artifact")
        recorded.append(artifact["sha256"])
    if "artifacts" in report:
        if path.name not in report["artifacts"]:
            raise ValueError("Baseline artifacts has no exact filename entry")
        artifact = report["artifacts"][path.name]
        if "path" in artifact and Path(artifact["path"]).name != path.name:
            raise ValueError("Baseline artifact path and filename key differ")
        recorded.append(artifact["sha256"])
    if not recorded or any(value != digest(path) for value in recorded):
        raise ValueError(
            "Baseline per-feed artifact differs from its recorded evaluation"
        )
    return report


def source_digest(source):
    result = hashlib.sha256()
    for path in sorted((Path(source) / "avito_ranker").glob("*.py")):
        result.update(path.name.encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def versions():
    packages = (
        "catboost",
        "torch",
        "numpy",
        "pandas",
        "pyarrow",
        "rtdl_num_embeddings",
    )
    result = {name: importlib.metadata.version(name) for name in packages}
    result["python"] = platform.python_version()
    if (
        result["catboost"] != CATBOOST_VERSION
        or result["rtdl_num_embeddings"] != "0.0.12"
    ):
        raise ValueError("Use catboost==1.2.8 and rtdl_num_embeddings==0.0.12")
    return result


def require_free_gpu():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    active = [
        int(line.strip()) for line in output.splitlines() if line.strip().isdigit()
    ]
    others = [pid for pid in active if pid != os.getpid()]
    if others:
        raise RuntimeError(
            f"Another GPU compute process is present: {others}; run sequentially"
        )


def stage_indices(dataset, count):
    """Nested deterministic uniform subsets of complete eligible train feeds."""
    if count > len(dataset.eligible):
        raise ValueError(
            f"Requested {count} feeds; only {len(dataset.eligible)} are informative"
        )
    order = np.random.default_rng(42).permutation(len(dataset.eligible))
    return np.sort(dataset.eligible[order[:count]])


def extract(args, split, indices, store, dataset, directory):
    import torch
    from features import feature_names, scalar_matrix
    from tqdm.auto import tqdm

    from avito_ranker.data import collate_feeds
    from avito_ranker.features import prepare_batch

    directory = Path(directory)
    names = feature_names(args["feature_set"], args["exposure_index"] is not None)
    specification = {
        "schema": "catboost-whole-feed-scalars-v1",
        "source_digest": EXPECTED_SOURCE,
        "cache_fingerprint": dataset.manifests[0]["fingerprint"],
        "indices_sha256": hashlib.sha256(
            indices.astype(np.int64).tobytes()
        ).hexdigest(),
        "feature_names": names,
        "exposure_index_sha256": store.exposure_index.manifest_sha256
        if store.exposure_index
        else None,
        "versions": args["versions"],
    }
    marker = directory / "manifest.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["specification"] != specification:
            raise ValueError("Existing scalar cache belongs to another input recipe")
        for name, identity in saved["files"].items():
            if (directory / name).stat().st_size != identity["bytes"]:
                raise ValueError(f"Truncated scalar cache: {name}")
            if "sha256" in identity and digest(directory / name) != identity["sha256"]:
                raise ValueError(f"Scalar cache identity changed: {name}")
        return load_table(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lengths = dataset.candidate_lengths[indices]
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    rows = int(offsets[-1])
    required = rows * (4 * len(names) + 1 + 4) + 2 * 1024**3
    if shutil.disk_usage(directory).free < required:
        raise OSError(
            f"Scalar extraction needs at least {required / 1024**3:.1f} GiB free"
        )
    x = np.lib.format.open_memmap(
        directory / "x.npy", mode="w+", dtype="float32", shape=(rows, len(names))
    )
    y = np.lib.format.open_memmap(
        directory / "binary_y.npy", mode="w+", dtype="int8", shape=(rows,)
    )
    items = np.lib.format.open_memmap(
        directory / "item_id.npy", mode="w+", dtype="int32", shape=(rows,)
    )
    records = {
        key: []
        for key in (
            "feed_id",
            "user_id",
            "positive_count",
            "history_length",
            "timestamp",
        )
    }
    checks = {
        "all_candidate_rows_retained": True,
        "labels_match_source": True,
        "feed_ids_match_source": True,
        "normalized_labels_not_cached_as_binary": True,
    }
    torch.set_num_threads(args["threads"])
    with (
        torch.no_grad(),
        tqdm(total=len(indices), desc=f"Extract {split}", unit="feed") as progress,
    ):
        for start in range(0, len(indices), args["extract_batch"]):
            selected = indices[start : start + args["extract_batch"]]
            raw_rows = [dataset[int(index)] for index in selected]
            b = prepare_batch(collate_feeds(raw_rows), store)
            matrix = scalar_matrix(
                b, args["feature_set"], args["exposure_index"] is not None
            )
            mask = b["candidate_mask"]
            target = b["target"][mask].numpy()
            raw_y = np.concatenate([row["target"] for row in raw_rows])
            raw_items = np.concatenate([row["item_id"] for row in raw_rows])
            np.testing.assert_array_equal(target, raw_y)
            np.testing.assert_array_equal(b["item_id"][mask].numpy(), raw_items)
            np.testing.assert_array_equal(
                mask.sum(1).numpy(), lengths[start : start + len(selected)]
            )
            np.testing.assert_array_equal(
                b["feed_id"].numpy(), [row["feed_id"] for row in raw_rows]
            )
            if not np.isin(target, (0, 1)).all():
                raise ValueError("Only labeled train/validation splits are allowed")
            a, z = offsets[start], offsets[start + len(selected)]
            if matrix.shape != (z - a, len(names)):
                raise ValueError("Feature rows changed whole-feed candidate boundaries")
            x[a:z], y[a:z], items[a:z] = matrix, target, raw_items
            for key in ("feed_id", "user_id", "timestamp"):
                records[key].extend(b[key].tolist())
            positives = ((b["target"] == 1) & mask).sum(1).numpy()
            np.testing.assert_array_equal(positives, b["positives"].numpy())
            records["positive_count"].extend(positives.tolist())
            records["history_length"].extend(b["history_mask"].sum(1).tolist())
            progress.update(len(selected))
    x.flush()
    y.flush()
    items.flush()
    metadata = {
        key: np.asarray(value, dtype=np.int64) for key, value in records.items()
    }
    metadata.update(candidate_count=lengths, source_index=indices, offsets=offsets)
    if len(np.unique(metadata["feed_id"])) != len(indices):
        raise ValueError("Feed IDs are not unique within this split")
    np.savez(directory / "groups.npz", **metadata)
    files = {
        name: {"bytes": (directory / name).stat().st_size}
        for name in ("x.npy", "binary_y.npy", "item_id.npy", "groups.npz")
    }
    files["groups.npz"]["sha256"] = digest(directory / "groups.npz")
    files["binary_y.npy"]["sha256"] = digest(directory / "binary_y.npy")
    files["item_id.npy"]["sha256"] = digest(directory / "item_id.npy")
    atomic_json(
        marker,
        {
            "specification": specification,
            "rows": rows,
            "feeds": len(indices),
            "alignment_checks": checks,
            "files": files,
        },
    )
    return load_table(directory)


def load_table(directory):
    directory = Path(directory)
    with np.load(directory / "groups.npz", allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files}
    table = {
        "x": np.load(directory / "x.npy", mmap_mode="r"),
        "y": np.load(directory / "binary_y.npy", mmap_mode="r"),
        "groups": metadata,
        "manifest": json.loads((directory / "manifest.json").read_text()),
    }
    offsets = metadata["offsets"]
    if (
        offsets[0] != 0
        or offsets[-1] != len(table["y"])
        or len(table["x"]) != len(table["y"])
    ):
        raise ValueError("Cached group offsets do not cover all scalar rows")
    np.testing.assert_array_equal(np.diff(offsets), metadata["candidate_count"])
    np.testing.assert_array_equal(
        np.add.reduceat(table["y"].astype(np.int64), offsets[:-1]),
        metadata["positive_count"],
    )
    return table


def pool(matrix, names, labels=None, groups=None):
    import pandas as pd
    from catboost import Pool

    frame = pd.DataFrame(matrix, columns=names, copy=False)
    frame["candidate_category"] = frame["candidate_category"].astype(np.int32)
    return Pool(
        frame, label=labels, group_id=groups, cat_features=["candidate_category"]
    )


def fit_stage(args):
    started = time.monotonic()
    source = Path(args["source"])
    if source_digest(source) != EXPECTED_SOURCE or versions() != args["versions"]:
        raise ValueError("Frozen source or package versions changed")
    sys.path.insert(0, str(source))
    import psutil
    from avito_ranker.exposure import ExposureIndex
    from catboost import CatBoostRanker
    from preflight import checks

    from avito_ranker.data import FeedDataset
    from avito_ranker.features import EmbeddingStore

    directory = Path(args["stage_dir"])
    checks_result = checks(source)
    atomic_json(directory / "preflight.json", checks_result)
    cache, data = Path(args["cache"]), Path(args["data"])
    train_data, val_data = FeedDataset([cache / "train"]), FeedDataset([cache / "val"])
    if train_data.manifests[0]["fingerprint"] == val_data.manifests[0]["fingerprint"]:
        raise ValueError("Train and validation cache fingerprints are identical")
    validate_baseline_report(
        args["baseline"],
        args["baseline_report"],
        [val_data.manifests[0]["fingerprint"]],
    )
    raw_val_groups = {
        "feed_id": np.fromfile(cache / "val/feed_id.bin", dtype=np.int32),
        "user_id": np.fromfile(cache / "val/user_id.bin", dtype=np.int32),
        "candidate_count": val_data.candidate_lengths,
        "positive_count": np.fromfile(cache / "val/positives.bin", dtype=np.int32),
    }
    baseline = align_baseline(args["baseline"], raw_val_groups, args["baseline_metric"])
    from features import feature_names

    train_indices = stage_indices(train_data, args["feeds"])
    train_rows = int(train_data.candidate_lengths[train_indices].sum())
    feature_count = len(
        feature_names(args["feature_set"], args["exposure_index"] is not None)
    )
    required_host = train_rows * (2 * 4 * feature_count + 32) + 2 * 1024**3
    available_host = psutil.virtual_memory().available
    if available_host < required_host:
        report = {
            "status": "skipped_resources",
            "train_feeds": args["feeds"],
            "train_rows": train_rows,
            "required_host_bytes_estimate": required_host,
            "available_host_bytes": available_host,
            "reason": "Conservative Pool memory estimate failed before scalar extraction",
            "source_digest": EXPECTED_SOURCE,
            "versions": args["versions"],
            "total_seconds": time.monotonic() - started,
        }
        atomic_json(directory / "report.json", report)
        print(json.dumps(report), flush=True)
        return
    exposure = (
        ExposureIndex(args["exposure_index"], [cache / "train"], "cpu")
        if args["exposure_index"]
        else None
    )
    tables = {}
    for split, dataset, selection, folder in (
        (
            "train",
            train_data,
            train_indices,
            directory / "scalars",
        ),
        (
            "val",
            val_data,
            np.arange(len(val_data)),
            Path(args["run"]) / "validation_scalars",
        ),
    ):
        store = EmbeddingStore(
            [data / split], device="cpu", on_gpu=False, exposure_index=exposure
        )
        store.validate_dataset(dataset)
        tables[split] = extract(args, split, selection, store, dataset, folder)
    train, val = tables["train"], tables["val"]
    names = train["manifest"]["specification"]["feature_names"]
    if names != val["manifest"]["specification"]["feature_names"]:
        raise ValueError("Train and validation feature order differ")
    np.testing.assert_array_equal(
        baseline,
        align_baseline(args["baseline"], val["groups"], args["baseline_metric"]),
    )
    training_labels = normalized_labels(train["y"], train["groups"]["offsets"])
    group_ids = np.repeat(
        train["groups"]["feed_id"], train["groups"]["candidate_count"]
    )
    boundary = np.r_[
        0, np.flatnonzero(group_ids[1:] != group_ids[:-1]) + 1, len(group_ids)
    ]
    np.testing.assert_array_equal(boundary, train["groups"]["offsets"])
    estimated_host_bytes = 2 * train["x"].nbytes + len(train["y"]) * 32 + 2 * 1024**3
    if psutil.virtual_memory().available < estimated_host_bytes:
        raise MemoryError(
            f"Pool construction needs approximately {estimated_host_bytes / 1024**3:.1f} GiB available RAM"
        )
    require_free_gpu()
    # Catch GPU loss/label/categorical support on actual complete feeds, including the longest.
    sizes = train["groups"]["candidate_count"]
    selected = np.unique([0, int(sizes.argmin()), int(sizes.argmax())])
    offsets = train["groups"]["offsets"]
    smoke_rows = np.concatenate(
        [np.arange(offsets[i], offsets[i + 1]) for i in selected]
    )
    smoke_pool = pool(
        train["x"][smoke_rows],
        names,
        training_labels[smoke_rows],
        group_ids[smoke_rows],
    )
    smoke = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=2,
        depth=7,
        learning_rate=0.05,
        task_type="GPU",
        devices="0",
        gpu_ram_part=0.75,
        random_seed=42,
        one_hot_max_size=54,
        allow_writing_files=False,
        verbose=False,
    )
    smoke.fit(smoke_pool)
    if not np.isfinite(smoke.predict(smoke_pool)).all():
        raise FloatingPointError(
            "GPU fractional-label smoke test produced nonfinite scores"
        )
    checks_result.update(
        gpu_fractional_querysoftmax=True, gpu_smoke_max_candidates=int(sizes.max())
    )
    atomic_json(directory / "preflight.json", checks_result)
    del smoke, smoke_pool, smoke_rows
    gc.collect()
    train_pool = pool(train["x"], names, training_labels, group_ids)
    del group_ids, training_labels
    gc.collect()
    require_free_gpu()
    params = {
        "loss_function": "QuerySoftMax",
        "iterations": args["iterations"],
        "depth": 7,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "task_type": "GPU",
        "devices": "0",
        "gpu_ram_part": 0.75,
        "one_hot_max_size": 54,
        "border_count": 128,
        "thread_count": args["threads"],
        "verbose": 100,
        "metric_period": 100,
        "train_dir": str(directory / "training"),
        "save_snapshot": True,
        "snapshot_interval": 120,
        "snapshot_file": str(directory / "training.snapshot"),
        "use_best_model": False,
    }
    atomic_json(
        directory / "fit_recipe.json",
        {
            "parameters": params,
            "binary_metric_labels_sha256": val["manifest"]["files"]["binary_y.npy"][
                "sha256"
            ],
            "train_feeds": len(train["groups"]["feed_id"]),
            "train_rows": len(train["y"]),
            "train_target": "binary_y / positives_in_same_complete_feed",
            "all_group_target_masses_one": True,
            "group_boundaries_verified": True,
            "validation_labels_are_binary": True,
            "baseline_alignment": "exact full feed set and metadata",
        },
    )
    fit_started = time.monotonic()
    model = CatBoostRanker(**params)
    model.fit(train_pool)
    fit_seconds = time.monotonic() - fit_started
    model.save_model(directory / "model.cbm")
    del train_pool
    gc.collect()
    scores = np.empty(len(val["y"]), dtype=np.float64)
    for start in range(0, len(scores), 250_000):
        stop = min(start + 250_000, len(scores))
        scores[start:stop] = model.predict(
            pool(val["x"][start:stop], names), thread_count=args["threads"]
        )
    metrics = ndcg(scores, val["y"], val["groups"]["offsets"])
    result_arrays = {
        key: value for key, value in val["groups"].items() if key != "offsets"
    }
    result_arrays.update(ndcg_original=metrics, ndcg_baseline=baseline)
    np.savez_compressed(directory / "validation_per_feed.npz", **result_arrays)
    # The training score is descriptive and uses a deterministic subset of whole feeds.
    rng = np.random.default_rng(43)
    chosen = np.sort(rng.choice(args["feeds"], min(4096, args["feeds"]), replace=False))
    offsets = train["groups"]["offsets"]
    rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in chosen])
    train_scores = model.predict(
        pool(train["x"][rows], names), thread_count=args["threads"]
    )
    train_metric = ndcg(
        train_scores, train["y"][rows], np.r_[0, np.cumsum(np.diff(offsets)[chosen])]
    )
    importance = sorted(
        zip(names, model.get_feature_importance(type="PredictionValuesChange")),
        key=lambda pair: -pair[1],
    )
    report = {
        "status": "complete",
        "source_digest": EXPECTED_SOURCE,
        "versions": args["versions"],
        "train_feeds": args["feeds"],
        "train_rows": len(train["y"]),
        "validation_feeds": len(metrics),
        "iterations": int(model.tree_count_),
        "ndcg_full": float(metrics.mean()),
        "baseline_ndcg_full": float(baseline.mean()),
        "f1_ndcg_full": float(
            ndcg(val["x"][:, 0], val["y"], val["groups"]["offsets"]).mean()
        ),
        "f3_ndcg_full": float(
            ndcg(val["x"][:, 2], val["y"], val["groups"]["offsets"]).mean()
        ),
        "paired_delta": float((metrics - baseline).mean()),
        "better_feeds": int((metrics > baseline).sum()),
        "worse_feeds": int((metrics < baseline).sum()),
        "train_subset_ndcg": float(train_metric.mean()),
        "train_subset_feeds": len(chosen),
        "fit_seconds": fit_seconds,
        "total_seconds": time.monotonic() - started,
        "feature_set": args["feature_set"],
        "features": len(names),
        "feature_importance_prediction_values_change": [
            {"feature": n, "importance": float(v)} for n, v in importance
        ],
        "baseline_sha256": digest(args["baseline"]),
        "baseline_report_sha256": digest(args["baseline_report"]),
        "model_sha256": digest(directory / "model.cbm"),
        "per_feed_sha256": digest(directory / "validation_per_feed.npz"),
        "interpretation": "A scalar-signal diagnostic, not an information ceiling or a final sampling policy. "
        "Full feature set adds raw event fractions; these are not the NN learned event embeddings. "
        "No target statistics, IDs, candidate positions, validation labels or future exposures enter features.",
    }
    atomic_json(directory / "report.json", report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "train_feeds",
                    "ndcg_full",
                    "paired_delta",
                    "fit_seconds",
                )
            }
        ),
        flush=True,
    )


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--source", type=Path, default=Path("/content/avito_ranker_unified_signals_src")
    )
    parser.add_argument(
        "--data", type=Path, default=Path("/content/avito_ml_2026/competition")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("/content/avito_ranker_cache_v2")
    )
    parser.add_argument(
        "--run", type=Path, default=Path("/content/runs/catboost_diagnostic_full_v1")
    )
    parser.add_argument("--mirror", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--baseline-metric", default="ndcg_original")
    parser.add_argument("--exposure-index", type=Path)
    parser.add_argument("--feature-set", choices=("common", "full"), default="full")
    parser.add_argument("--stages", type=int, nargs="+", default=[100_000, 1_000_000])
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--budget-minutes", type=float, default=120)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--extract-batch", type=int, default=64)
    args = parser.parse_args()
    if not args.worker and (
        args.baseline is None
        or min(*args.stages, args.iterations, args.threads, args.extract_batch) < 1
        or not 0 < args.budget_minutes < float("inf")
    ):
        parser.error("Baseline and positive finite budgets are required")
    if args.stages != sorted(set(args.stages)):
        parser.error("Stages must be strictly increasing unique feed counts")
    if args.feature_set == "common" and args.exposure_index:
        parser.error("Exposure is an added feature; choose --feature-set full")
    if args.mirror and args.mirror.resolve() == args.run.resolve():
        parser.error("Local run and mirror must differ")
    if not args.worker:
        args.baseline_report = args.baseline_report or args.baseline.with_suffix(
            ".json"
        )
        for key in (
            "source",
            "data",
            "cache",
            "run",
            "mirror",
            "baseline",
            "baseline_report",
            "exposure_index",
        ):
            value = getattr(args, key)
            if value is not None:
                setattr(args, key, value.resolve())
    return args


def mirror_outputs(run, mirror):
    if not mirror:
        return
    for path in run.rglob("*"):
        if (
            path.is_file()
            and "scalars" not in path.parts
            and "validation_scalars" not in path.parts
            and path.suffix in (".json", ".npz", ".cbm", ".snapshot")
        ):
            destination = mirror / path.relative_to(run)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            shutil.copy2(path, temporary)
            os.replace(temporary, destination)


def main():
    args = arguments()
    if args.worker:
        settings = json.loads(args.worker.read_text())
        try:
            fit_stage(settings)
        except Exception as error:
            atomic_json(
                Path(settings["stage_dir"]) / "failure.json",
                {"error_type": type(error).__name__, "error": str(error)},
            )
            raise
        return
    started = time.monotonic()
    args.run.mkdir(parents=True, exist_ok=True)
    configuration = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "worker"
    }
    configuration["versions"] = versions()
    configuration["source_digest"] = source_digest(args.source)
    if configuration["source_digest"] != EXPECTED_SOURCE:
        raise ValueError("Use the exact frozen unified_signals source bundle")
    configuration["baseline_sha256"] = digest(args.baseline)
    configuration["baseline_report_sha256"] = digest(args.baseline_report)
    configuration["cache_manifests"] = {
        split: digest(args.cache / split / "manifest.json")
        for split in ("train", "val")
    }
    configuration["helpers"] = {
        path.name: digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))
    }
    recipe = args.run / "campaign_recipe.json"
    if recipe.exists():
        previous = json.loads(recipe.read_text())
        previous["budget_minutes"] = configuration["budget_minutes"]
        if previous != configuration:
            raise ValueError("Campaign recipe changed; use a new run directory")
    atomic_json(recipe, configuration)
    reports = []
    status = "complete"
    for count in args.stages:
        directory = args.run / f"feeds_{count}"
        completed = directory / "report.json"
        if completed.exists():
            saved = json.loads(completed.read_text())
            if saved["status"] == "complete":
                if (
                    saved["source_digest"] != EXPECTED_SOURCE
                    or saved["versions"] != configuration["versions"]
                    or saved["train_feeds"] != count
                    or saved["iterations"] != args.iterations
                    or saved["feature_set"] != args.feature_set
                    or saved["baseline_sha256"] != configuration["baseline_sha256"]
                    or saved["model_sha256"] != digest(directory / "model.cbm")
                    or saved["per_feed_sha256"]
                    != digest(directory / "validation_per_feed.npz")
                ):
                    raise ValueError(
                        "Completed stage artifacts differ from the pinned campaign"
                    )
                reports.append(saved)
                print(
                    json.dumps(
                        {"status": "reused_completed_stage", "train_feeds": count}
                    ),
                    flush=True,
                )
                continue
        remaining = args.budget_minutes * 60 - (time.monotonic() - started)
        if reports:
            previous = reports[-1]
            estimate = 1.5 * previous["total_seconds"] * count / previous["train_feeds"]
            if remaining < estimate:
                status = "next_stage_skipped_by_budget_estimate"
                break
        if remaining <= 0:
            status = "budget_exhausted"
            break
        settings = {**configuration, "feeds": count, "stage_dir": str(directory)}
        path = directory / "worker_recipe.json"
        atomic_json(path, settings)
        try:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(path)],
                check=True,
                timeout=remaining,
            )
        except subprocess.TimeoutExpired:
            status = "time_budget_reached"
            break
        except subprocess.CalledProcessError as error:
            status = f"stage_failed_exit_{error.returncode}"
            break
        reports.append(json.loads((directory / "report.json").read_text()))
        if reports[-1]["status"] == "skipped_resources":
            status = "next_stage_skipped_resources"
            break
        mirror_outputs(args.run, args.mirror)
    atomic_json(
        args.run / "campaign_report.json",
        {
            "status": status,
            "elapsed_seconds": time.monotonic() - started,
            "stages": reports,
            "next_stage_requires_new_budget": status != "complete",
            "snapshot_files": [
                str(path.relative_to(args.run)) for path in args.run.rglob("*.snapshot")
            ],
        },
    )
    mirror_outputs(args.run, args.mirror)
    print(
        json.dumps(
            {
                "status": status,
                "completed_stages": sum(r["status"] == "complete" for r in reports),
            }
        ),
        flush=True,
    )
    if status.startswith("stage_failed"):
        raise RuntimeError(status)


if __name__ == "__main__":
    main()
