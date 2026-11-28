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
CONTROLS = (2, 3)
BASELINE_RUNNER = "9596aaec1b05752a3a10f25f1b0f644ef38be0ad55f4fbb414a9dfe50582010f"
BASELINE_MODEL = "0d14552ff4e7b673b32b8e3f2c5b0bc894c4a36520ea8ed498474cea31b1e25d"
BASELINE_CONFIG = "30e45e6e8c3431dfd4bdad97a7201618e5afb6dbf21756c6df16fe8bbac9f713"
INTENT_MODEL = "bc8ac8ecabce84c6eca84aa67ef973d9961846a7a430f3d4f622cd8b645ecd4b"
INTENT_CONFIG = "e616c2ffc684e61709faaf155d1c10b3cb479c82033c4f1af0ab6f857235e345"
MODEL_FACTORY = "mono_encoder_decoder_intent_v1.build_fresh_model"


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


def verify_control(stem, mirror_stem, epoch, campaign_sha, expected_npz):
    import numpy as np

    for suffix in (".json", ".npz"):
        if sha(stem.with_suffix(suffix)) != sha(mirror_stem.with_suffix(suffix)):
            raise ValueError(f"Completed global512 epoch{epoch} local/Drive mismatch.")
    record = read(stem.with_suffix(".json"))
    if (
        tuple(record[k] for k in ("step", "epoch", "next_group", "seen_feeds", "feeds"))
        != (epoch * GROUPS, epoch, 0, epoch * ELIGIBLE, VAL)
        or record["mono_campaign_sha256"] != campaign_sha
        or record["per_feed_sha256"] != expected_npz
        or sha(stem.with_suffix(".npz")) != expected_npz
    ):
        raise ValueError(
            f"Completed global512 epoch{epoch} endpoint differs from its explicit control pin."
        )
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as arrays:
        scores = arrays["ndcg_original"]
        if (
            len(scores) != VAL
            or len(np.unique(arrays["feed_id"])) != VAL
            or not np.isfinite(scores).all()
            or abs(
                float(scores.mean(dtype=np.float64))
                - record["metrics"]["validation/ndcg"]
            )
            > 1e-12
        ):
            raise ValueError("Control per-feed scores disagree with its JSON.")


def intent_controls(args, config, model_config, knots_sha, manifests, indices_sha):
    """Bind completed global512 whole-feed endpoints, never an unfinished live control."""
    root, mirror = Path(args.baseline_run), Path(args.baseline_mirror)
    pins = {
        name: matched(root / name, root, mirror)
        for name in ("identity.json", f"{MODE}/status.json")
    }
    document = read(root / "identity.json")
    baseline = document["identity"]
    status = read(root / MODE / "status.json")
    expected_model = {
        **model_config.to_dict(),
        "feature_schema": "mono-history213-query512-head2265-v2",
    }
    expected_model.pop("history_encoding")
    expected_model.pop("history_repeat")
    if (
        document["identity_sha256"] != args.baseline_identity_sha256
        or canonical_sha(baseline) != args.baseline_identity_sha256
        or baseline["runner_sha256"] != BASELINE_RUNNER
        or baseline["model_source_sha256"] != BASELINE_MODEL
        or baseline["model_config_sha256"] != BASELINE_CONFIG
        or baseline["schema"] != "fresh-mono-width-d512-v3-monitor-only"
        or baseline["knots_digest"] != knots_sha
        or baseline["cache_manifests"] != manifests
        or baseline["train_indices_sha256"] != indices_sha
        or canonical_sha(baseline["model"]) != canonical_sha(expected_model)
        or canonical_sha(baseline["training"]) != canonical_sha(config.to_dict())
        or status["status"] != "completed_fixed_endpoint"
        or tuple(status[k] for k in ("step", "seen_feeds", "epoch", "next_group"))
        != (END, 3 * ELIGIBLE, 3, 0)
    ):
        raise ValueError(
            "Intent comparison requires the completed matched global512 recipe."
        )
    controls = {
        epoch: root / MODE / f"validation_step_{epoch * GROUPS:06d}"
        for epoch in CONTROLS
    }
    for epoch, stem in controls.items():
        verify_control(
            stem,
            mirror / stem.relative_to(root),
            epoch,
            args.baseline_identity_sha256,
            getattr(args, f"baseline_epoch{epoch}_npz_sha256"),
        )
    if canonical_sha(status["fixed_endpoint"]) != canonical_sha(
        read(controls[3].with_suffix(".json"))
    ):
        raise ValueError("Completed baseline status and final endpoint disagree.")
    return controls, {
        "identity_sha256": args.baseline_identity_sha256,
        "artifact_sha256": pins,
        "runner_sha256": BASELINE_RUNNER,
        "model_source_sha256": BASELINE_MODEL,
    }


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
        args.model_sha256 != INTENT_MODEL
        or args.model_config_sha256 != INTENT_CONFIG
        or tree_sha(model_source) != args.model_sha256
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
    if (
        model_config.width,
        model_config.heads,
        model_config.ffn_width,
        model_config.history_layers,
        model_config.candidate_layers,
    ) != (512, 8, 2048, 2, 4):
        raise ValueError("This campaign admits only the declared d512 intent trial.")
    if (
        model_config.history_encoding != "newest_first_prefix"
        or model_config.history_repeat != "prefix_embedding_address"
        or model_config.feature_schema != "mono-prefix-address213-query512-head2265-v1"
    ):
        raise ValueError("Protected-prefix model policies differ from this campaign.")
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
    controls, baseline = intent_controls(
        args, config, model_config, knots_digest(knots), manifests, indices_sha
    )
    identity = {
        "schema": "fresh-mono-prefix-intent-d512-v4-monitor-only",
        "resource_policy": {
            "compute_units": "monitor_only",
            "endpoint": "fixed_three_epochs_26859_updates",
            "wall": "explicit_operational_emergency_guard_not_CU_derived",
        },
        "gate_policy": "Fresh own identity/source/config CUDA gate including prefix raw-input counterfactual and gradient checks; no adoption from global512 or another variant.",
        "model_factory": MODEL_FACTORY,
        "baseline_d512": baseline,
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
                "baseline_run",
                "baseline_mirror",
            )
        },
        "comparison_limits": "Fresh prefix-intent512 versus completed global512; same width/heads/FFN/parameter count, native numeric/global summaries, logical352/micro64, exposure/objective/schedule. Protected token replaces full-history raw-ID multiplicity by prefix observable-address count; history SA is newest-first prefix-causal. Common initialized tensors match, but dropout/training trajectories differ. One seed and reused validation; no semantic-session or isolated-mask quality guarantee.",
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
    path = ctx.run / "preflight.json"
    if not path.exists():
        mirror_file(ctx.mirror / "preflight.json", ctx.mirror, ctx.run)
    matched(path, ctx.run, ctx.mirror)
    gate = read(path)
    if gate["status"] != "passed" or gate["identity_sha256"] != ctx.identity_sha:
        raise ValueError(
            "Require this intent/config/source identity's own passed CUDA gate."
        )
    return gate
