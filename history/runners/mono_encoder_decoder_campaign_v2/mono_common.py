"""Pinned data/knots and explicit standalone model configuration."""

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

NATIVE = "decf81e4b73e52efe21851111f2c8ab0365023ff2705b01a7d561573e3102bdb"
HELPERS = "bca9e3fe7414068fe0574a7f8a45f5e0827d4c207dc542b3f82be4b918962b80"
H_CAMPAIGN = "f4cbbc4792da39bc1d516de833eeecf8a13bb25a5e91c37f0a80a9fc3690ab76"
PARENT = "de6370cf6ebd1864e9b4c861beacbfe1ac34acc15e35610450688f2eab2e791e"
MODE, END, ELIGIBLE, GROUPS, VAL = "mono_encoder_decoder", 26859, 3151201, 8953, 14423
CONTROLS = {
    2: (
        0.37951265125406825,
        "c337b3ab3f8a1728593f3ed3170af6c5d76cc26242deadee67804cecdba3c785",
    ),
    3: (
        0.38178450148487353,
        "e6d6676bcb65979bd74f57e21915bee634f502c2d778e22fbfdbb898ba8a5c8f",
    ),
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha(directory):
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_file(name, path, package=False):
    path = Path(path).resolve()
    previous = sys.modules.get(name)
    if previous is not None:
        if Path(previous.__file__).resolve() != path:
            raise ImportError(f"Different module already occupies {name}.")
        return previous
    options = {"submodule_search_locations": [str(path.parent)]} if package else {}
    spec = importlib.util.spec_from_file_location(name, path, **options)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def helpers(args):
    root = Path(args.helpers).resolve()
    if tree_sha(root) != HELPERS:
        raise ValueError("Frozen helper source changed.")
    return load_file("mono_frozen_utilities", root / "common.py")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", "utf-8")
    os.replace(temporary, path)


def mirror_file(path, root, mirror):
    import shutil

    path = Path(path)
    destination = Path(mirror) / path.relative_to(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(path, temporary)
    if sha(path) != sha(temporary):
        raise OSError(f"Persistent copy checksum mismatch: {path}")
    os.replace(temporary, destination)


def persist(ctx, name, value):
    path = ctx.run / name
    atomic_json(path, value)
    mirror_file(path, ctx.run, ctx.mirror)


def matched(path, local, mirror):
    peer = Path(mirror) / Path(path).relative_to(local)
    if sha(path) != sha(peer):
        raise ValueError(f"Local/Drive mismatch: {path}")
    return sha(path)


def verify_control(stem, mirror_stem, epoch):
    import numpy as np

    for suffix in (".json", ".npz"):
        if sha(stem.with_suffix(suffix)) != sha(mirror_stem.with_suffix(suffix)):
            raise ValueError(f"Historical H{epoch} local/Drive mismatch.")
    record = read(stem.with_suffix(".json"))
    expected, digest = CONTROLS[epoch]
    if (
        tuple(record[k] for k in ("step", "epoch", "next_group", "seen_feeds", "feeds"))
        != (epoch * GROUPS, epoch, 0, epoch * ELIGIBLE, VAL)
        or record["signal_campaign_sha256"] != H_CAMPAIGN
        or record["per_feed_sha256"] != digest
        or sha(stem.with_suffix(".npz")) != digest
        or abs(record["metrics"]["validation/ndcg"] - expected) > 1e-12
    ):
        raise ValueError(
            f"Historical H{epoch} endpoint differs from the fixed control."
        )
    with np.load(stem.with_suffix(".npz")) as arrays:
        scores = arrays["ndcg_original"]
        if (
            len(scores) != VAL
            or abs(float(scores.mean(dtype=np.float64)) - expected) > 1e-12
        ):
            raise ValueError("Control per-feed scores disagree with its JSON.")


def load_context(args, gpu):
    os.environ.update(
        {k: "2" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    )
    source, model_source = (
        Path(args.source).resolve(),
        Path(args.model_source).resolve(),
    )
    if tree_sha(source / "avito_ranker") != NATIVE:
        raise ValueError("Frozen native package changed.")
    if (
        tree_sha(model_source) != args.model_sha256
        or sha(args.model_config) != args.model_config_sha256
    ):
        raise ValueError("Explicit standalone source or model configuration changed.")
    if sha(args.parent) != PARENT:
        raise ValueError("Train-only knots parent changed.")
    mirror = Path(args.mirror).resolve()
    if not mirror.parent.is_dir():
        raise FileNotFoundError("Mount the persistent Drive parent before this worker.")
    sys.path.insert(0, str(source))
    import numpy as np
    import torch

    from avito_ranker.checkpoint import read_checkpoint
    from avito_ranker.config import TrainConfig
    from avito_ranker.data import FeedDataset
    from avito_ranker.features import EmbeddingStore
    from avito_ranker.knots import knots_digest
    from avito_ranker.workflow import ranking_loader

    if (
        Path(sys.modules[TrainConfig.__module__].__file__).resolve().parent
        != source / "avito_ranker"
    ):
        raise ImportError("Another avito_ranker package is already imported.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    if gpu:
        helpers(args).require_free_gpu()
    original_root = Path(args.campaign_run)
    gate_path = original_root / "preflight.json"
    gate_sha = matched(gate_path, original_root, args.campaign_mirror)
    original_gate = read(gate_path)
    original = original_gate["identity"]
    if (
        original_gate["status"] != "passed"
        or canonical_sha(original) != H_CAMPAIGN
        or original_gate["identity_sha256"] != H_CAMPAIGN
        or original["source_sha256"] != NATIVE
    ):
        raise ValueError("Historical H campaign provenance changed.")
    parent = read_checkpoint(args.parent)
    knots, metadata = parent["knots"], parent["metadata"]
    if (
        str(torch.__version__) != metadata["torch_version"]
        or knots_digest(knots) != original["knots_digest"]
    ):
        raise ValueError("PyTorch version or train-only knots differ.")
    del parent
    config = TrainConfig(**{**original["training"], "epochs": 3.0, "micro_batch": 64})
    if (
        config.seed != 42
        or config.logical_batch != 352
        or config.schedule_epochs != 3
        or config.validate_every_steps != 4477
        or config.learning_rate != 3e-4
        or config.warmup_fraction != 0.05
        or config.min_lr_ratio != 0.1
        or config.attention_budget != 132000000
    ):
        raise ValueError("Historical ordinary-CE optimization recipe changed.")
    model_module = load_file(
        "mono_ranker_model", model_source / "__init__.py", package=True
    )
    model_config = model_module.MonoConfig(**read(args.model_config))
    if canonical_sha(model_config.to_dict()) != canonical_sha(read(args.model_config)):
        raise ValueError("Model config must explicitly serialize every field.")
    datasets = {s: FeedDataset([Path(args.cache) / s]) for s in ("train", "val")}
    maximum = {
        s: {
            "candidates": int(d.candidate_lengths.max()),
            "history": int(d.history_lengths.max()),
        }
        for s, d in datasets.items()
    }
    if any(row["candidates"] > 300 or row["history"] > 256 for row in maximum.values()):
        raise ValueError("Stress shape M300/H256 does not cover this cache.")
    for split, key in (("train", "train"), ("val", "validation")):
        if [m["fingerprint"] for m in datasets[split].manifests] != metadata["data"][
            key
        ]:
            raise ValueError(f"Changed {split} data.")
    indices_sha = hashlib.sha256(datasets["train"].eligible.tobytes()).hexdigest()
    manifests = {s: sha(Path(args.cache) / s / "manifest.json") for s in datasets}
    versions = {name: importlib.metadata.version(name) for name in original["versions"]}
    if (
        len(datasets["train"].eligible) != ELIGIBLE
        or len(datasets["val"]) != VAL
        or indices_sha != original["train_indices_sha256"]
        or manifests != original["cache_manifests"]
        or versions != original["versions"]
        or not set(knots["sources"]).issubset(metadata["data"]["train"])
        or math.ceil(ELIGIBLE / config.logical_batch) != GROUPS
    ):
        raise ValueError(
            "Data, versions, eligibility, knots or exposure differ from H."
        )
    loaders = {
        s: ranking_loader(d, config, training=s == "train") for s, d in datasets.items()
    }
    if not np.array_equal(loaders["val"].batch_sampler.indices, np.arange(VAL)):
        raise ValueError("Validation must include every feed exactly once.")
    stores = {
        s: EmbeddingStore(
            [Path(args.data) / s], device="cuda" if gpu else "cpu", on_gpu=False
        )
        for s in datasets
    }
    for s, dataset in datasets.items():
        stores[s].validate_dataset(dataset)
    controls = {
        2: original_root / "factorized_history/validation_step_017906",
        3: Path(args.control_epoch3),
    }
    mirrors = {
        2: Path(args.campaign_mirror) / "factorized_history/validation_step_017906",
        3: Path(args.control_epoch3_mirror),
    }
    for epoch in CONTROLS:
        verify_control(controls[epoch], mirrors[epoch], epoch)
    identity = {
        "schema": "fresh-mono-encoder-decoder-v2-monitor-only",
        "resource_policy": {
            "compute_units": "monitor_only",
            "endpoint": "fixed_three_epochs_26859_updates",
            "wall": "explicit_operational_emergency_guard_not_CU_derived",
        },
        "gate_origin": {
            "run": str(Path(args.gate_origin_run).resolve()),
            "mirror": str(Path(args.gate_origin_mirror).resolve()),
            "source": str(Path(args.gate_origin_source).resolve()),
            "preflight_sha256": args.origin_preflight_sha256,
        },
        "native_source_sha256": NATIVE,
        "model_source_sha256": args.model_sha256,
        "model_config_sha256": args.model_config_sha256,
        "helpers_sha256": HELPERS,
        "runner_sha256": tree_sha(Path(__file__).parent),
        "knots_parent_sha256": PARENT,
        "knots_digest": knots_digest(knots),
        "model": model_config.to_dict(),
        "training": config.to_dict(),
        "fresh_seed": 42,
        "groups_per_epoch": GROUPS,
        "train_indices_sha256": indices_sha,
        "cache_manifests": manifests,
        "actual_maximum_lengths": maximum,
        "validation_feeds": VAL,
        "versions": versions,
        "original_H_preflight_sha256": gate_sha,
        "original_H_campaign_sha256": H_CAMPAIGN,
        "controls": {
            str(e): {
                "json": sha(p.with_suffix(".json")),
                "npz": sha(p.with_suffix(".npz")),
            }
            for e, p in controls.items()
        },
        "execution_paths": {
            k: str(Path(getattr(args, k)).resolve())
            for k in (
                "source",
                "model_source",
                "model_config",
                "helpers",
                "parent",
                "data",
                "cache",
                "run",
                "mirror",
                "campaign_run",
                "campaign_mirror",
                "control_epoch3",
                "control_epoch3_mirror",
            )
        },
        "comparison_limits": "Fresh whole-recipe replacement; no common-weight or stochastic-trajectory match to H. Same logical feeds/exposure/objective/schedule; micro64 versus historical128. One seed and reused validation.",
    }
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    mirror.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        args=args,
        run=run,
        mirror=mirror,
        identity=identity,
        identity_sha=canonical_sha(identity),
        config=config,
        model_config=model_config,
        model_module=model_module,
        datasets=datasets,
        loaders=loaders,
        stores=stores,
        knots=knots,
        controls=controls,
    )


def fresh_model(ctx):
    model, audit = ctx.model_module.build_fresh_model(
        ctx.knots, ctx.model_config, seed=42
    )
    if audit["trained_weights_loaded"] or audit["seed"] != 42:
        raise ValueError("The standalone factory did not initialize a fresh model.")
    if canonical_sha(model.configuration()) != canonical_sha(ctx.identity["model"]):
        raise ValueError("Instantiated configuration differs from the prepared recipe.")
    return model, audit


def require_preflight(ctx):
    from mono_policy import adopted_gate

    return adopted_gate(ctx)
