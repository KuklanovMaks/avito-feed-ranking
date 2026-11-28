"""Frozen fresh campaign extended only for the missing history+field cell."""

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

MODES = ("control", "factorized_history", "field_numeric", "factorized_joint")
TRAIN_MODES = ("factorized_joint",)
REFERENCE_SOURCE_SHA = (
    "f3a8fa49595cb8ba4f7a8e67442a2b0cfef7f32487d8b0417471ef84f5d00245"
)
REFERENCE_CAMPAIGN_SHA = (
    "d601ea098c632d8eccb6eae499ab43931bb3a28b73b55ab698048435c8a86170"
)
PARENT_SHA = "de6370cf6ebd1864e9b4c861beacbfe1ac34acc15e35610450688f2eab2e791e"
PARENT_SOURCE_SHA = "7f431933414ba48b6efd515cec6b328a9ace730e3459856f00e1efb81214b007"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tree_sha(path):
    digest = hashlib.sha256()
    for file in sorted(Path(path).glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def mirror_file(path, root, mirror):
    path, root, mirror = Path(path), Path(root), Path(mirror)
    destination = mirror / path.relative_to(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(path, temporary)
    if sha(temporary) != sha(path):
        raise OSError(f"Persistent copy checksum mismatch: {path}")
    os.replace(temporary, destination)


def require_free_gpu():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The campaign requires one visible CUDA GPU.")
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    others = [
        int(line) for line in result.stdout.splitlines() if line.strip().isdigit()
    ]
    if any(pid != os.getpid() for pid in others):
        raise RuntimeError(f"Another CUDA process is active: {others}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The common BF16 recipe requires BF16 support.")


def load_context(args, gpu=True):
    """Load existing caches and train-only knots; never load mature model weights."""
    thread_environment = {
        name: "2"
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    os.environ.update(thread_environment)
    source = Path(args.source).resolve()
    if tree_sha(source / "avito_ranker") != args.source_sha256:
        raise ValueError("Signal source differs from the pinned package.")
    reference_source = Path(args.reference_source).resolve()
    if tree_sha(reference_source / "avito_ranker") != REFERENCE_SOURCE_SHA:
        raise ValueError("The frozen routing reference source changed.")
    if sha(args.parent) != PARENT_SHA:
        raise ValueError("The train-only knots parent checkpoint changed.")
    mirror = Path(args.mirror).resolve()
    if not mirror.parent.is_dir():
        raise FileNotFoundError(
            "Persistent parent directory is absent; mount Drive first."
        )
    if (
        str(mirror).startswith("/content/drive/")
        and not Path("/content/drive/MyDrive").is_dir()
    ):
        raise FileNotFoundError("Google Drive is not mounted.")
    sys.path.insert(0, str(source))
    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)

    from avito_ranker.checkpoint import read_checkpoint
    from avito_ranker.config import ModelConfig, TrainConfig
    from avito_ranker.data import FeedDataset
    from avito_ranker.features import EmbeddingStore
    from avito_ranker.knots import knots_digest
    from avito_ranker.workflow import ranking_loader

    if (
        Path(sys.modules[ModelConfig.__module__].__file__).resolve().parent
        != source / "avito_ranker"
    ):
        raise ImportError("A different avito_ranker package is already imported.")
    if gpu:
        require_free_gpu()
    parent = read_checkpoint(args.parent)
    metadata, knots = parent["metadata"], parent["knots"]
    if metadata["source_digest"] != PARENT_SOURCE_SHA:
        raise ValueError("Parent source is not the selected V6 source.")
    if metadata["torch_version"] != str(torch.__version__):
        raise ValueError("Use the parent PyTorch version for this controlled campaign.")
    if knots_digest(knots) != metadata["knots_digest"]:
        raise ValueError("Parent knots do not match their digest.")
    del parent
    expected = {
        "width": 768,
        "heads": 12,
        "history_layers": 0,
        "candidate_layers": 4,
        "ffn_width": 3072,
        "max_history": 256,
        "dropout": 0.1,
        "ple_width": 16,
        "ple_bins": 32,
        "numeric_hidden": 512,
        "numeric_width": 256,
        "head_hidden": [512, 256],
        "local_skip": True,
        "event_summary": True,
        "drop_f4": False,
    }
    if json.loads(json.dumps(metadata["model"])) != expected:
        raise ValueError("Parent architecture differs from the frozen H0C4 V6 recipe.")
    model_configs = {
        mode: ModelConfig(**expected, routing_mode="late_compact", signal_mode=mode)
        for mode in MODES
    }
    datasets = {
        split: FeedDataset([Path(args.cache) / split]) for split in ("train", "val")
    }
    for split, key in (("train", "train"), ("val", "validation")):
        if [m["fingerprint"] for m in datasets[split].manifests] != metadata["data"][
            key
        ]:
            raise ValueError(f"The {split} cache is not the pinned development split.")
    if not set(knots["sources"]).issubset(metadata["data"]["train"]):
        raise ValueError("Knots must be fitted exclusively on the training split.")
    groups = math.ceil(len(datasets["train"].eligible) / 352)
    config = TrainConfig(
        seed=42,
        epochs=1.0,
        schedule_epochs=3.0,
        learning_rate=3e-4,
        weight_decay=0.01,
        logical_batch=352,
        micro_batch=128,
        attention_budget=132_000_000,
        workers=4,
        prefetch_factor=2,
        validate_every_steps=math.ceil(groups / 2),
        log_every=20,
        diagnostics_every=250,
        conflict_every=500,
        checkpoint_every=360,
    )
    loaders = {
        split: ranking_loader(ds, config, training=split == "train")
        for split, ds in datasets.items()
    }
    stores = {
        split: EmbeddingStore(
            [Path(args.data) / split], device="cuda" if gpu else "cpu", on_gpu=False
        )
        for split in datasets
    }
    for split, dataset in datasets.items():
        stores[split].validate_dataset(dataset)
    if not np.array_equal(
        loaders["val"].batch_sampler.indices, np.arange(len(datasets["val"]))
    ):
        raise ValueError("Validation must contain every feed exactly once.")
    identity = {
        "schema": "fresh-factorized-signals-campaign-v1",
        "source_sha256": args.source_sha256,
        "reference_source_sha256": REFERENCE_SOURCE_SHA,
        "reference_campaign_sha256": REFERENCE_CAMPAIGN_SHA,
        "runner_sha256": tree_sha(Path(__file__).parent),
        "knots_parent_sha256": PARENT_SHA,
        "knots_digest": knots_digest(knots),
        "model_configs": {
            mode: json.loads(json.dumps(vars(value)))
            for mode, value in model_configs.items()
        },
        "training": config.to_dict(),
        "groups_per_epoch": groups,
        "train_indices_sha256": hashlib.sha256(
            datasets["train"].eligible.tobytes()
        ).hexdigest(),
        "cache_manifests": {
            split: sha(Path(args.cache) / split / "manifest.json") for split in datasets
        },
        "validation_feeds": len(datasets["val"]),
        "cpu_threads": {
            "environment": thread_environment,
            "torch_intra_op": torch.get_num_threads(),
            "torch_inter_op": torch.get_num_interop_threads(),
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "rtdl_num_embeddings", "tensorboard")
        },
    }
    reference = verify_reference_run(args.reference_run, identity)
    identity["reused_control"] = reference
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    mirror.mkdir(parents=True, exist_ok=True)
    ctx = SimpleNamespace(
        args=args,
        run=run,
        mirror=mirror,
        identity=identity,
        identity_sha=canonical_sha(identity),
        knots=knots,
        config=config,
        model_configs=model_configs,
        datasets=datasets,
        loaders=loaders,
        stores=stores,
        reference_source=reference_source,
    )
    from joint_contract import bind_original_controls

    return bind_original_controls(ctx)


def verify_reference_run(directory, identity):
    """Reusing an endpoint requires both its provenance and the same data recipe."""
    root = Path(directory)
    preflight = json.loads((root / "preflight.json").read_text())
    original = preflight["identity"]
    if (
        preflight["status"] != "passed"
        or preflight["identity_sha256"] != REFERENCE_CAMPAIGN_SHA
        or canonical_sha(original) != REFERENCE_CAMPAIGN_SHA
        or original["source_sha256"] != REFERENCE_SOURCE_SHA
    ):
        raise ValueError("The reused compact reference has different provenance.")
    for key in (
        "knots_parent_sha256",
        "knots_digest",
        "training",
        "groups_per_epoch",
        "train_indices_sha256",
        "cache_manifests",
        "validation_feeds",
        "cpu_threads",
        "versions",
    ):
        if canonical_sha(original[key]) != canonical_sha(identity[key]):
            raise ValueError(f"The reused compact reference has a different {key}.")
    config = dict(identity["model_configs"]["control"])
    config.pop("signal_mode")
    if original["model_configs"]["late_compact"] != config:
        raise ValueError("The reused compact model configuration differs.")
    endpoint = root / "late_compact/validation_step_008953.json"
    record = json.loads(endpoint.read_text())
    values = endpoint.with_suffix(".npz")
    if (
        record["step"] != identity["groups_per_epoch"]
        or record["epoch"] != 1
        or record["next_group"] != 0
        or record["endpoint_kind"] != "full_epoch"
        or record["feeds"] != identity["validation_feeds"]
        or record["routing_campaign_sha256"] != REFERENCE_CAMPAIGN_SHA
        or record["per_feed_sha256"] != sha(values)
    ):
        raise ValueError("Reused control endpoint is incomplete or inconsistent.")
    snapshot = root / "late_compact/epoch1_snapshot"
    status = json.loads((snapshot / "status.json").read_text())
    campaign = json.loads((snapshot / "campaign.json").read_text())
    checkpoint_sha = sha(snapshot / "last.pt")
    initialization = campaign["initialization"]
    if (
        status["status"] != "completed_fixed_endpoint"
        or status["mode"] != "late_compact"
        or status["fixed_endpoint"] != record
        or status["last_checkpoint_sha256"] != checkpoint_sha
        or campaign["identity_sha256"] != REFERENCE_CAMPAIGN_SHA
        or canonical_sha(campaign["identity"]) != REFERENCE_CAMPAIGN_SHA
        or initialization != preflight["modes"]["late_compact"]["initialization"]
        or initialization["trained_weights_loaded"] is not False
    ):
        raise ValueError(
            "The reused control's immutable epoch1 snapshot is inconsistent."
        )
    return {
        "mode": "original routing late_compact",
        "step": record["step"],
        "ndcg": record["metrics"]["validation/ndcg"],
        "endpoint_json_sha256": sha(endpoint),
        "per_feed_sha256": sha(values),
        "checkpoint_sha256": checkpoint_sha,
        "initialization": initialization,
        "comparison_note": "Fresh control state and shared-summary eval parity must pass GPU preflight. Same recipe/data; native CUDA scatter nondeterminism remains. No claim of identical new training trajectory.",
    }


def frozen_reference_model(ctx):
    """Import the frozen package under a separate name, never replacing active imports."""
    name = "routing_signal_reference"
    root = ctx.reference_source / "avito_ranker"
    if name not in sys.modules:
        specification = importlib.util.spec_from_file_location(
            name, root / "__init__.py", submodule_search_locations=[str(root)]
        )
        module = importlib.util.module_from_spec(specification)
        sys.modules[name] = module
        specification.loader.exec_module(module)
    config_module = importlib.import_module(name + ".config")
    initialization = importlib.import_module(name + ".initialization")
    configuration = vars(ctx.model_configs["control"]).copy()
    configuration.pop("signal_mode")
    return initialization.build_fresh_model(
        config_module.ModelConfig(**configuration), ctx.knots, seed=42
    )


def fresh_model(ctx, mode):
    from avito_ranker.initialization import build_fresh_model

    from avito_ranker.checkpoint import seed_everything

    seed_everything(42)
    return build_fresh_model(ctx.model_configs[mode], ctx.knots, seed=42)


def persist(ctx, name, value):
    path = ctx.run / name
    atomic_json(path, value)
    mirror_file(path, ctx.run, ctx.mirror)


def require_preflight(ctx):
    path = ctx.run / "preflight.json"
    report = json.loads(path.read_text())
    if (
        report.get("status") != "passed"
        or report.get("identity_sha256") != ctx.identity_sha
    ):
        raise ValueError("A matching completed CUDA preflight is required.")
    if set(report.get("modes", {})) != set(MODES):
        raise ValueError("All three architectures must pass the same preflight.")
    return report
