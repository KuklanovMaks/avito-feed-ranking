"""Explicit source/index lineage and immutable CE3/CE4 artifacts."""

import hashlib
import importlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = "decf81e4b73e52efe21851111f2c8ab0365023ff2705b01a7d561573e3102bdb"
HELPERS = "ffb580f7c7129911fd4d48370cb5bbf7e629f70f4be273ebf5fce15b7fac02e0"
CE4_SOURCE = "45e64fe9a2a3f687fdea929ea53b06c6535f7517c15971c36c45ee7ca7d65d4a"
CE4_IDENTITY = "b486c5357ec8b7ea8ae28f44d8458e140b3ea8ff4e0619dcea2f23d099fdb98b"
PRIOR_SOURCE = "e2429ece1b0577f3ae7fd46094f4bad7ca7133aa3814c8f26456841ac097b92d"
INDEX_SOURCE = "b2a6bde7f96f6a7286371f525090e98604b4e512c6c32f696a3ef2da62b45535"
INDEX_CONTRACT = "8926e4cbd609cc75a233efc2828ea41f535706d54fce868a87d6f1dccef6d4f2"
PARENT = "c8b76ec197ee59b3c4dc2176592d2d16a94df026337fc30a295b37274bc01627"
KNOTS = "e85082bb89c1cf80256413a39194d86ebbee9f84dc2f2628bd2a3d4ac8731895"
START, END, ELIGIBLE, VAL = 26859, 35812, 3151201, 14423
GPU_LOCK = "/content/routing_architectures_v1/.matched_extension.lock"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def tree(path):
    value = hashlib.sha256()
    for file in sorted(Path(path).glob("*.py")):
        value.update(file.name.encode())
        value.update(file.read_bytes())
    return value.hexdigest()


def module_file(name, path, package=False):
    path = Path(path).resolve()
    if name in sys.modules:
        module = sys.modules[name]
        if Path(module.__file__).resolve() != path:
            raise ImportError(f"Conflicting imported module: {name}")
        return module
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bootstrap(args):
    for path, expected in (
        (Path(args.source) / "avito_ranker", SOURCE),
        (args.helpers, HELPERS),
        (args.ce4_source, CE4_SOURCE),
        (Path(args.prior_source) / "avito_ranker", PRIOR_SOURCE),
        (Path(args.index_source) / "avito_ranker", INDEX_SOURCE),
        (Path(__file__).parent, args.runner_sha256),
    ):
        if tree(path) != expected:
            raise ValueError(f"Source pin mismatch: {path}")
    if sha(Path(args.stats_source) / "contract.py") != INDEX_CONTRACT:
        raise ValueError("Original temporal/count contract changed.")
    sys.path[:0] = [args.source, args.helpers, args.ce4_source]
    for name, directory in (
        ("common", args.helpers),
        ("avito_ranker", Path(args.source) / "avito_ranker"),
    ):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve().parent != Path(directory).resolve():
            raise ImportError(f"Wrong canonical package: {name}")
    module_file(
        "_frozen_prior_source",
        Path(args.prior_source) / "avito_ranker/__init__.py",
        package=True,
    )
    builder = importlib.import_module(
        "_frozen_prior_source.target_prior"
    ).prepare_target_prior
    contract = module_file(
        "_frozen_prior_index_contract", Path(args.stats_source) / "contract.py"
    )
    return builder, contract


def matching(local, mirror):
    if (
        not Path(local).is_file()
        or not Path(mirror).is_file()
        or sha(local) != sha(mirror)
    ):
        raise ValueError(f"Missing or mismatched local/Drive artifact: {local}")
    return sha(local)


def publish(args, name, value):
    from common import atomic_json, mirror_file

    path = Path(args.run) / name
    atomic_json(path, value)
    mirror_file(path, Path(args.run), Path(args.mirror))


def endpoint(root, step, epoch, campaign):
    import math

    from compare_per_feed import load

    root = Path(root)
    record = read(root / f"validation_step_{step:06d}.json")
    path = root / f"validation_step_{step:06d}.npz"
    values = load(path, "ndcg_original")
    metric = record["metrics"]["validation/ndcg"]
    if (
        (record["step"], record["epoch"], record["next_group"], record["seen_feeds"])
        != (step, epoch, 0, epoch * ELIGIBLE)
        or record["feeds"] != VAL
        or len(values["feed_id"]) != VAL
        or record["endpoint_kind"] != "full_epoch"
        or record["signal_campaign_sha256"] != campaign
        or record["per_feed_sha256"] != sha(path)
        or not math.isfinite(metric)
        or not -1e-12 <= metric <= 1 + 1e-12
        or (
            (values["ndcg_original"] < -1e-12) | (values["ndcg_original"] > 1 + 1e-12)
        ).any()
        or not math.isclose(
            float(values["ndcg_original"].mean(dtype="float64")),
            metric,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("Full official endpoint identity/metric mismatch.")
    return record, values


def validate_ce4(args):
    """Require completed native CE4; no fallback control or new training here."""
    import numpy as np
    import torch

    root, mirror = Path(args.ce4_run), Path(args.ce4_mirror)
    binding = read(root / "identity.json")
    identity = binding["identity"]
    files = {
        "identity.json": matching(root / "identity.json", mirror / "identity.json")
    }
    if (
        digest(identity) != binding["identity_sha256"]
        or binding["identity_sha256"] != CE4_IDENTITY
        or identity["runner_sha256"] != CE4_SOURCE
        or identity["source_sha256"] != SOURCE
        or identity["helpers_sha256"] != HELPERS
        or identity["parent_sha256"] != PARENT
        or (identity["start_step"], identity["end_step"]) != (START, END)
    ):
        raise ValueError(
            "Reused CE4 identity/source/parent differs from the accepted protocol."
        )
    for relative, expected in identity["snapshots"].items():
        if matching(root / relative, mirror / relative) != expected:
            raise ValueError(f"CE4 parent snapshot changed: {relative}")
    parent = torch.load(
        root / "parent_snapshot/last.pt", map_location="cpu", weights_only=False
    )
    contract = module_file(
        "_native_ce4_contract", Path(args.ce4_source) / "contract.py"
    )
    contract.validate_payload(parent, identity, sha(root / "parent_snapshot/last.pt"))
    before = parent["metadata"]
    if (
        canonical(before) != canonical(identity["parent_metadata"])
        or before["source_digest"] != SOURCE
        or before["model"]["signal_mode"] != "factorized_history"
        or before["model"]["routing_mode"] != "late_compact"
        or before["knots_digest"] != KNOTS
    ):
        raise ValueError("Original CE3 model/knots changed.")
    for relative in (
        "status.json",
        "noop_preflight.json",
        "ce4/status.json",
        "ce4/last.pt",
        f"ce4/validation_step_{END:06d}.json",
        f"ce4/validation_step_{END:06d}.npz",
    ):
        files[relative] = matching(root / relative, mirror / relative)
    if (
        read(root / "status.json")["status"] != "completed_fixed_epoch4"
        or read(root / "noop_preflight.json")["status"] != "passed"
        or read(root / "noop_preflight.json")["identity_sha256"] != digest(identity)
    ):
        raise ValueError("CE4 is incomplete or its actual-parent gate did not pass.")
    final = torch.load(root / "ce4/last.pt", map_location="cpu", weights_only=False)
    after = final["metadata"]
    if set(after) != set(before) | {"ce_floor_extension"}:
        raise ValueError("Reused CE4 has unexpected model/training metadata.")
    for key in (
        "model",
        "data",
        "source_digest",
        "knots_digest",
        "torch_version",
        "loss_pair",
        "signal_campaign_sha256",
        "trainable_parameters",
    ):
        if canonical(after[key]) != canonical(before[key]):
            raise ValueError(f"Reused CE4 changed {key}.")
    expected_extension = {
        "from_step": START,
        "previous_epochs": 3,
        "new_epochs": 4,
        "schedule_epochs": 3.0,
        "lr_after_schedule": before["training"]["learning_rate"]
        * before["training"]["min_lr_ratio"],
    }
    expected_floor = {
        "identity": identity,
        "start_step": START,
        "end_step": END,
        "objective": "original native ordinary CE; no runtime override",
        "schedule_epochs": 3.0,
        "floor_lr": before["training"]["learning_rate"]
        * before["training"]["min_lr_ratio"],
        "inherited_best_may_precede_phase": True,
        "primary_result": "LAST at fixed step 35812, not selected best",
    }
    if (
        final.get("inference_only")
        or tuple(final[k] for k in ("step", "epoch", "next_group", "seen_feeds"))
        != (END, 4, 0, 4 * ELIGIBLE)
        or canonical(after["training"])
        != canonical({**before["training"], "epochs": 4})
        or after["extensions"] != before["extensions"] + [expected_extension]
        or canonical(after["ce_floor_extension"]) != canonical(expected_floor)
        or not final["optimizer"]["state"]
        or len(final["optimizer"]["param_groups"]) != 2
    ):
        raise ValueError(
            "CE4 did not preserve the native schedule/Adam/objective lineage."
        )
    record, values = endpoint(root / "ce4", END, 4, identity["campaign_sha256"])
    _, original_values = endpoint(
        root / "parent_snapshot", START, 3, identity["campaign_sha256"]
    )
    for key in (
        "feed_id",
        "user_id",
        "timestamp",
        "history_length",
        "candidate_count",
        "positive_count",
        "missing_user",
    ):
        if not np.array_equal(values[key], original_values[key]):
            raise ValueError(f"Control validation population differs: {key}")
    status = read(root / "ce4/status.json")
    if (
        status["status"] != "completed_fixed_endpoint"
        or status["arm"] != "ce_floor_epoch4"
        or status["endpoint"] != record
        or status["checkpoint_sha256"] != files["ce4/last.pt"]
    ):
        raise ValueError("CE4 status is not bound to the completed LAST/endpoint.")
    return parent, identity, files


def load_index(args, contract):
    if (
        sha(Path(args.positive_index) / "manifest.json") != args.positive_index_sha256
        or sha(Path(args.exposure_index) / "manifest.json")
        != args.exposure_index_sha256
    ):
        raise ValueError("Explicit actual prior-index manifest pins do not match.")
    exposure = contract.load_exposure(
        args.index_source, args.exposure_index, Path(args.cache) / "train"
    )
    return contract.PositiveIndex(
        args.positive_index, exposure, Path(args.cache) / "train"
    )


def execution(args):
    return {
        k: v
        for k, v in vars(args).items()
        if k not in {"phase", "child", "lease_fds", "reviewed_preflight_sha256"}
    }


def prepare(args, builder, contract):
    import torch
    from common import mirror_file
    from prior_adapter import migrate

    if torch.cuda.is_initialized():
        raise RuntimeError("Preparation must be CPU-only.")
    parent, ce4_identity, reused = validate_ce4(args)
    index = load_index(args, contract)
    feature_spec = {
        "columns": list(sys.modules[builder.__module__].FEATURE_NAMES),
        "positive_index_sha256": index.manifest_sha256,
        "exposure_index_sha256": args.exposure_index_sha256,
        "contract_sha256": INDEX_CONTRACT,
        "builder_source_sha256": PRIOR_SOURCE,
        "as_of": "completed Moscow feed days for train; frozen full train for val/test; outcome-arrival delays unobserved",
    }
    signature = digest(feature_spec)
    root, mirror = Path(args.run), Path(args.mirror)
    snapshots = {}

    def copy(source, relative):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        mirror_file(target, root, mirror)
        snapshots[relative] = matching(target, mirror / relative)

    for name in (
        "last.pt",
        "preflight.json",
        f"validation_step_{START:06d}.json",
        f"validation_step_{START:06d}.npz",
    ):
        copy(Path(args.ce4_run) / "parent_snapshot" / name, "parent_snapshot/" + name)
    for name, directory in (
        ("runner", Path(__file__).parent),
        ("base/avito_ranker", Path(args.source) / "avito_ranker"),
        ("helpers", Path(args.helpers)),
        ("prior/avito_ranker", Path(args.prior_source) / "avito_ranker"),
        ("index/avito_ranker", Path(args.index_source) / "avito_ranker"),
        ("ce4", Path(args.ce4_source)),
    ):
        for file in sorted(directory.glob("*.py")):
            copy(file, f"sources/{name}/{file.name}")
    copy(Path(args.stats_source) / "contract.py", "sources/stats/contract.py")
    migrations = {}
    for arm in ("none", "outcomes"):
        payload, migrations[arm] = migrate(parent, arm, signature, args.runner_sha256)
        path = root / f"initial_{arm}.pt"
        torch.save(payload, path)
        mirror_file(path, root, mirror)
        snapshots[path.name] = matching(path, mirror / path.name)
    identity = {
        "schema": "factorized-prior-head-pair-v1",
        "execution": execution(args),
        "parent_sha256": PARENT,
        "source_sha256": SOURCE,
        "runner_sha256": args.runner_sha256,
        "feature_spec": feature_spec,
        "feature_contract": signature,
        "ce4_identity": ce4_identity,
        "reused_ce4_files": reused,
        "snapshots": snapshots,
        "start_step": START,
        "end_step": END,
        "new_parameters": 2560,
        "migrations": migrations,
    }
    publish(
        args,
        "identity.json",
        {"identity": identity, "identity_sha256": digest(identity)},
    )
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation initialized CUDA.")


def verify(args):
    root, mirror = Path(args.run), Path(args.mirror)
    matching(root / "identity.json", mirror / "identity.json")
    record = read(root / "identity.json")
    identity = record["identity"]
    if digest(identity) != record["identity_sha256"] or identity[
        "execution"
    ] != execution(args):
        raise ValueError("Bound pair identity/CLI changed.")
    for relative, expected in identity["snapshots"].items():
        if matching(root / relative, mirror / relative) != expected:
            raise ValueError(f"Prepared snapshot changed: {relative}")
    _, ce4, files = validate_ce4(args)
    if ce4 != identity["ce4_identity"] or files != identity["reused_ce4_files"]:
        raise ValueError("Reused completed CE4 changed after preparation.")
    return identity


def context(args, identity, builder, contract):
    import importlib.metadata

    import numpy as np
    import torch
    from prior_adapter import PriorLoader

    from avito_ranker import TrainConfig
    from avito_ranker.data import FeedDataset
    from avito_ranker.features import EmbeddingStore
    from avito_ranker.workflow import ranking_loader

    parent = torch.load(
        Path(args.run) / "parent_snapshot/last.pt",
        map_location="cpu",
        weights_only=False,
    )
    metadata = parent["metadata"]
    gate = read(Path(args.run) / "parent_snapshot/preflight.json")
    if (
        digest(gate["identity"]) != gate["identity_sha256"]
        or gate["identity_sha256"] != metadata["signal_campaign_sha256"]
        or gate["status"] != "passed"
    ):
        raise ValueError("Original campaign gate identity changed.")
    for name, version in gate["identity"]["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Native runtime version changed: {name}")
    config = TrainConfig(**metadata["training"])
    index = load_index(args, contract)
    datasets, raw_loaders, loaders, stores = {}, {}, {}, {}
    for split, key in (("train", "train"), ("val", "validation")):
        dataset = FeedDataset([Path(args.cache) / split])
        loader = ranking_loader(dataset, config, training=split == "train")
        store = EmbeddingStore([Path(args.data) / split], device="cuda", on_gpu=False)
        store.validate_dataset(dataset)
        if (
            sha(Path(args.cache) / split / "manifest.json")
            != gate["identity"]["cache_manifests"][split]
            or [m["fingerprint"] for m in dataset.manifests] != metadata["data"][key]
        ):
            raise ValueError("Pinned cache/source bank population changed.")
        expected = (
            metadata["data"]["sampler"]["indices_digest"]
            if split == "train"
            else metadata["data"]["validation_indices_digest"]
        )
        if (
            hashlib.sha256(loader.batch_sampler.indices.tobytes()).hexdigest()
            != expected
        ):
            raise ValueError("Native selected feed population changed.")
        datasets[split], raw_loaders[split], stores[split] = dataset, loader, store
        loaders[split] = PriorLoader(
            loader, index, split, builder, identity["feature_contract"]
        )
    if (
        len(datasets["train"].eligible) != ELIGIBLE
        or raw_loaders["train"].batch_sampler.groups_per_epoch != 8953
        or not np.array_equal(raw_loaders["val"].batch_sampler.indices, np.arange(VAL))
    ):
        raise ValueError("Unexpected full training/validation population.")
    return SimpleNamespace(
        parent=parent,
        config=config,
        datasets=datasets,
        loaders=loaders,
        raw_loaders=raw_loaders,
        stores=stores,
        index=index,
        builder=builder,
    )
