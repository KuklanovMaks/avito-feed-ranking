"""Explicit, byte-preserving adoption of the v1 CUDA gate into policy-only v2."""

import copy
from pathlib import Path

from mono_common import (
    canonical_sha,
    matched,
    mirror_file,
    persist,
    read,
    sha,
    tree_sha,
)

ORIGIN_RUNNER = "ebebc7b367f3f01cf6f21ac4ca828585198d13dee892edda317402375b8c8c9e"
COMPUTE_FILES = (
    "mono_native_trainer.py",
    "mono_training.py",
    "mono_monitoring.py",
    "mono_preflight.py",
)
SNAPSHOTS = (
    "identity.json",
    "initialization.json",
    "preflight.json",
    "cost.json",
    "controls/H2.json",
    "controls/H2.npz",
    "controls/H3.json",
    "controls/H3.npz",
)


def compute_sources(ctx):
    origin = Path(ctx.args.gate_origin_source)
    current = Path(__file__).parent
    if tree_sha(origin) != ORIGIN_RUNNER:
        raise ValueError("Original v1 source is not the reviewed frozen package.")
    digests = {}
    for name in COMPUTE_FILES:
        digest = sha(origin / name)
        if sha(current / name) != digest:
            raise ValueError(f"Policy-only adoption changed computation: {name}.")
        digests[name] = digest
    return digests


def verify_equivalence(ctx, directory):
    """Whitelist only the declared policy, runner, schema and output-directory delta."""
    prepared = read(directory / "identity.json")
    old = prepared["identity"]
    if (
        canonical_sha(old) != prepared["identity_sha256"]
        or old["schema"] != "fresh-mono-encoder-decoder-v1"
        or old["runner_sha256"] != ORIGIN_RUNNER
        or old["execution_paths"]["run"] != ctx.identity["gate_origin"]["run"]
        or old["execution_paths"]["mirror"] != ctx.identity["gate_origin"]["mirror"]
    ):
        raise ValueError("Original v1 prepared identity or provenance changed.")
    expected = copy.deepcopy(old)
    expected["schema"] = "fresh-mono-encoder-decoder-v2-monitor-only"
    expected["runner_sha256"] = ctx.identity["runner_sha256"]
    expected["resource_policy"] = {
        "compute_units": "monitor_only",
        "endpoint": "fixed_three_epochs_26859_updates",
        "wall": "explicit_operational_emergency_guard_not_CU_derived",
    }
    expected["gate_origin"] = {
        "run": str(Path(ctx.args.gate_origin_run).resolve()),
        "mirror": str(Path(ctx.args.gate_origin_mirror).resolve()),
        "source": str(Path(ctx.args.gate_origin_source).resolve()),
        "preflight_sha256": ctx.args.origin_preflight_sha256,
    }
    for name in ("run", "mirror"):
        expected["execution_paths"][name] = ctx.identity["execution_paths"][name]
    if canonical_sha(expected) != ctx.identity_sha:
        raise ValueError("More than the declared v2 policy/output identity changed.")

    gate = read(directory / "preflight.json")
    cost = read(directory / "cost.json")
    gate_sha = sha(directory / "preflight.json")
    initialization = read(directory / "initialization.json")
    if (
        gate_sha != ctx.args.origin_preflight_sha256
        or gate.get("status") != "passed"
        or gate.get("identity_sha256") != prepared["identity_sha256"]
        or cost["identity_sha256"] != prepared["identity_sha256"]
        or cost["preflight_sha256"] != gate_sha
        or canonical_sha(gate["initialization"]) != canonical_sha(initialization)
        or canonical_sha(initialization)
        != canonical_sha(read(ctx.run / "initialization.json"))
    ):
        raise ValueError("Original gate/cost/fresh initialization do not agree.")
    for epoch in (2, 3):
        for suffix in (".json", ".npz"):
            name = f"controls/H{epoch}{suffix}"
            if sha(directory / name) != sha(ctx.run / name):
                raise ValueError("Adopted gate has different H control artifacts.")
            key = "json" if suffix == ".json" else "npz"
            if sha(directory / name) != old["controls"][str(epoch)][key]:
                raise ValueError("Original control snapshot differs from its identity.")
    return gate, prepared["identity_sha256"]


def adopt_gate(ctx):
    for root in (ctx.run, ctx.mirror):
        if (root / "gate_adoption.json").exists() or (root / "gate_origin").exists():
            raise FileExistsError(
                "Gate adoption already exists; preserve its evidence."
            )
    source, remote = Path(ctx.args.gate_origin_run), Path(ctx.args.gate_origin_mirror)
    digests = compute_sources(ctx)
    for name in SNAPSHOTS:
        matched(source / name, source, remote)
    _, origin_identity_sha = verify_equivalence(ctx, source)
    snapshot_digests = {}
    for name in SNAPSHOTS:
        target = ctx.run / "gate_origin" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / name).read_bytes())
        mirror_file(target, ctx.run, ctx.mirror)
        digest = matched(target, ctx.run, ctx.mirror)
        if digest != sha(source / name):
            raise OSError("Copied origin artifact changed.")
        snapshot_digests[name] = digest
    persist(
        ctx,
        "gate_adoption.json",
        {
            "status": "adopted_original_v1_gate_without_GPU_rerun",
            "identity_sha256": ctx.identity_sha,
            "origin_identity_sha256": origin_identity_sha,
            "origin_runner_sha256": ORIGIN_RUNNER,
            "origin_preflight_sha256": ctx.args.origin_preflight_sha256,
            "v2_runner_sha256": ctx.identity["runner_sha256"],
            "identical_compute_files": digests,
            "snapshots": snapshot_digests,
            "resource_policy": ctx.identity["resource_policy"],
            "scope": "Only resource admission and explicit adoption/provenance changed. Original CUDA evidence retains v1 identity and bytes; v2 is a new prepared/checkpoint identity. No CU stop threshold or required CU allocation.",
        },
    )
    adopted_gate(ctx)
    print(
        "[adopt] Original v1 CUDA gate verified; CU consumption is monitoring only.",
        flush=True,
    )


def adopted_gate(ctx):
    path = ctx.run / "gate_adoption.json"
    matched(path, ctx.run, ctx.mirror)
    adoption = read(path)
    if (
        adoption["status"] != "adopted_original_v1_gate_without_GPU_rerun"
        or adoption["identity_sha256"] != ctx.identity_sha
        or adoption["origin_runner_sha256"] != ORIGIN_RUNNER
        or adoption["v2_runner_sha256"] != ctx.identity["runner_sha256"]
        or adoption["origin_preflight_sha256"] != ctx.args.origin_preflight_sha256
        or adoption["resource_policy"] != ctx.identity["resource_policy"]
        or adoption["identical_compute_files"] != compute_sources(ctx)
        or set(adoption["snapshots"]) != set(SNAPSHOTS)
    ):
        raise ValueError("Explicit v1-to-v2 adoption contract changed.")
    directory = ctx.run / "gate_origin"
    for name, digest in adoption["snapshots"].items():
        if matched(directory / name, ctx.run, ctx.mirror) != digest:
            raise ValueError("Original gate evidence snapshot changed.")
    gate, origin_identity_sha = verify_equivalence(ctx, directory)
    if origin_identity_sha != adoption["origin_identity_sha256"]:
        raise ValueError("Original CUDA gate identity changed.")
    return gate
