"""Immutable original-parent, sidecar and reserve identities; no model mutation."""

import importlib
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

SOURCE_SHA = "decf81e4b73e52efe21851111f2c8ab0365023ff2705b01a7d561573e3102bdb"
HELPERS_SHA = "ffb580f7c7129911fd4d48370cb5bbf7e629f70f4be273ebf5fce15b7fac02e0"
LOSS_UTILS_SHA = "9af282a84a75be41cd4c4c1c75fa42ef4694dd981c77654e7d90503b52bb6204"
POSITION_SHA = "e29d822d7a7d81fdf564554ed046f66a00efa34d6dc3d14c44406ee5aac3ff58"
MANIFEST_SHA = "7e1f419928cbe30a7a00b0e495bf806f07f67db5b7e7b4f4a3c83d7cb6931db1"
START, END, ELIGIBLE = 17906, 26859, 3151201
MODE = "factorized_history"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def libraries(args):
    import hashlib

    def tree(path):
        digest = hashlib.sha256()
        for file in sorted(Path(path).glob("*.py")):
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
        return digest.hexdigest()

    expected = (
        (Path(args.source) / "avito_ranker", SOURCE_SHA),
        (Path(args.helpers), HELPERS_SHA),
        (Path(args.loss_utils), LOSS_UTILS_SHA),
        (Path(__file__).parent, args.runner_sha256),
    )
    if any(tree(path) != digest for path, digest in expected):
        raise ValueError("Pinned source, utilities or position runner changed.")
    sys.path[:0] = [
        str(Path(p).resolve()) for p in (args.source, args.helpers, args.loss_utils)
    ]
    common = importlib.import_module("common")
    if Path(common.__file__).resolve().parent != Path(args.helpers).resolve():
        raise ImportError("A different common utility module is loaded.")
    spec = importlib.util.spec_from_file_location(
        "position_parent_checks", Path(args.loss_utils) / "lineage.py"
    )
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return common, base


def sidecar_identity(args, common, base):
    local, mirror = Path(args.sidecar), Path(args.sidecar_mirror)
    for filename, digest in (
        ("manifest.json", MANIFEST_SHA),
        ("positions.int16.bin", POSITION_SHA),
    ):
        if base.matching(local / filename, mirror / filename, common) != digest:
            raise ValueError("The root-verified position artifact changed.")
    manifest = read(local / "manifest.json")
    if (
        manifest["status"] != "complete"
        or not manifest["local_complete"]
        or not manifest["mirror_complete"]
        or manifest["feeds_aligned"] != 3151208
        or manifest["candidates_written"] != 246745836
        or len(manifest["raw_sources_verified"]) != 512
        or manifest["local_sha256"] != POSITION_SHA
        or manifest["mirror_sha256"] != POSITION_SHA
        or (local / "positions.int16.bin").stat().st_size != 493491672
        or manifest["missing_positions"]
        or manifest["invalid_positions"]
        or manifest["cache_manifest_sha256"]
        != common.sha(Path(args.cache) / "train/manifest.json")
    ):
        raise ValueError("Sidecar completion, size or cache binding is inconsistent.")
    return {
        "manifest_sha256": MANIFEST_SHA,
        "position_sha256": POSITION_SHA,
        "cache_fingerprint": manifest["cache_fingerprint"],
        "bytes": 493491672,
        "cache_index_sha256": {
            name: common.sha(Path(args.cache) / "train" / name)
            for name in ("feed_id.bin", "candidate_offsets.bin")
        },
    }


def snapshot(args, common, base):
    import torch

    origin, persistent = Path(args.campaign_run), Path(args.campaign_mirror)
    gate = read(origin / "preflight.json")
    identity = gate["identity"]
    if (
        gate["status"] != "passed"
        or common.canonical_sha(identity) != gate["identity_sha256"]
        or identity["source_sha256"] != SOURCE_SHA
        or identity["runner_sha256"] != HELPERS_SHA
    ):
        raise ValueError("Original factorized preflight identity is inconsistent.")
    artifacts = {
        name: origin / MODE / name
        for name in (
            "last.pt",
            "status.json",
            "campaign.json",
            "recipe.json",
            "selection.json",
            "validation_step_017906.json",
            "validation_step_017906.npz",
        )
    }
    artifacts["preflight.json"] = origin / "preflight.json"
    for name, path in artifacts.items():
        peer = persistent / (name if name == "preflight.json" else f"{MODE}/{name}")
        base.matching(path, peer, common)
    digest = common.sha(artifacts["last.pt"])
    if digest != args.parent_sha256:
        raise ValueError("Selected original history epoch2 parent changed.")
    saved = torch.load(artifacts["last.pt"], map_location="cpu", weights_only=False)
    base.validate_parent(saved, gate, MODE, digest)
    record = base.endpoint(origin / MODE, START, 2, gate["identity_sha256"], common)
    status, campaign = read(artifacts["status.json"]), read(artifacts["campaign.json"])
    if (
        status["status"] != "completed_fixed_endpoint"
        or status["fixed_endpoint"] != record
        or status["last_checkpoint_sha256"] != digest
        or status["mode"] != MODE
        or campaign["identity"] != identity
        or campaign["identity_sha256"] != gate["identity_sha256"]
        or common.canonical_sha(read(artifacts["recipe.json"]))
        != common.canonical_sha(saved["metadata"])
    ):
        raise ValueError("Parent completion/campaign/recipe reports disagree.")
    result = {
        "schema": "factorized-position-pair-v1",
        "mode": MODE,
        "parent_sha256": digest,
        "parent_metadata": saved["metadata"],
        "campaign_sha256": gate["identity_sha256"],
        "source_sha256": SOURCE_SHA,
        "helpers_sha256": HELPERS_SHA,
        "loss_utilities_sha256": LOSS_UTILS_SHA,
        "runner_sha256": args.runner_sha256,
        "sidecar": sidecar_identity(args, common, base),
        "start_step": START,
        "end_step": END,
        "arms": ["ce", "position_ce"],
        "recipe": {
            "biases": 3,
            "anchor": "positions0-4:0",
            "edges": [5, 20, 50],
            "loss": "ordinary CE",
            "position_lr_multiplier": 10,
            "position_weight_decay": 0,
        },
        "snapshots": {},
    }
    del saved
    output, mirror = Path(args.run), Path(args.mirror)
    artifacts["position_manifest.json"] = Path(args.sidecar) / "manifest.json"
    for name, source in artifacts.items():
        destination = output / "parent_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        # The sidecar manifest gets an explicit name; binary data stays at its immutable pin.
        shutil.copyfile(source, destination)
        common.mirror_file(destination, output, mirror)
        result["snapshots"][str(destination.relative_to(output))] = base.matching(
            destination, mirror / destination.relative_to(output), common
        )
        if common.sha(source) != common.sha(destination):
            raise ValueError("Parent changed while taking the immutable snapshot.")
    for name, directory in (
        ("source/avito_ranker", Path(args.source) / "avito_ranker"),
        ("helpers", Path(args.helpers)),
        ("loss_utilities", Path(args.loss_utils)),
        ("runner", Path(__file__).parent),
    ):
        for source in sorted(directory.glob("*.py")):
            common.mirror_file(source, directory, output / "parent_snapshot" / name)
            copied = output / "parent_snapshot" / name / source.name
            common.mirror_file(copied, output, mirror)
            result["snapshots"][str(copied.relative_to(output))] = base.matching(
                copied, mirror / copied.relative_to(output), common
            )
    return result


def verify_snapshot(args, common, base):
    record = read(Path(args.run) / "identity.json")
    base.matching(
        Path(args.run) / "identity.json", Path(args.mirror) / "identity.json", common
    )
    identity = record["identity"]
    if common.canonical_sha(identity) != record["identity_sha256"]:
        raise ValueError("Position identity digest changed.")
    for relative, digest in identity["snapshots"].items():
        if (
            base.matching(
                Path(args.run) / relative, Path(args.mirror) / relative, common
            )
            != digest
        ):
            raise ValueError(f"Immutable snapshot changed: {relative}")
    if sidecar_identity(args, common, base) != identity["sidecar"]:
        raise ValueError("Position/cache identity changed since snapshot.")
    return identity


def cuda_gate(args, identity, common, base):
    local, mirror = Path(args.run), Path(args.mirror)
    base.matching(local / "cuda_preflight.json", mirror / "cuda_preflight.json", common)
    gate = read(local / "cuda_preflight.json")
    if (
        gate["status"] != "passed"
        or gate["updates"] != 3
        or gate["logical_batch"] != 352
        or gate["micro_batch_max"] != 128
        or gate["torch_version"] != identity["parent_metadata"]["torch_version"]
        or not all(
            gate.get(key) is True
            for key in (
                "bf16",
                "fused_adamw",
                "controlled_kernels",
                "unclipped_common_gradients_exact",
                "exact_named_optimizer_weights_rng_input_clip_cursor_parity",
            )
        )
        or any(
            gate[key] != identity[key]
            for key in ("parent_sha256", "source_sha256", "runner_sha256", "sidecar")
        )
    ):
        raise ValueError(
            "A matching complete controlled-kernel CUDA equivalence gate is required."
        )
    smoke = gate.get("treatment_smoke", {})
    records = smoke.get("records", [])
    if (
        smoke.get("status") != "passed"
        or smoke.get("updates") != 2
        or smoke.get("logical_batch") != 352
        or smoke.get("fresh_bias_adam_steps") != [1, 2]
        or smoke.get("lr_multiplier") != 10
        or smoke.get("weight_decay") != 0
        or smoke.get("validation_metric_computed") is not False
        or smoke.get("persisted_trained_checkpoint") is not False
        or not all(
            smoke.get(key) is True
            for key in (
                "supplied_position_alignment_verified",
                "finite_bias_gradient_and_update",
                "nonzero_bias_gradient_and_update",
                "bf16",
                "fused_adamw",
                "eval_without_position_exact",
                "eval_changed_position_exact",
            )
        )
        or len(records) != 2
        or any(
            not math.isfinite(record[name]) or record[name] < 0
            for record in records
            for name in ("bias_gradient_norm_after_global_clip", "bias_update_norm")
        )
        or not any(
            record["bias_gradient_norm_after_global_clip"] > 0 for record in records
        )
        or not any(record["bias_update_norm"] > 0 for record in records)
        or any(record["bias_lr"] != 10 * record["base_lr"] for record in records)
    ):
        raise ValueError("A complete discarded CUDA treatment smoke is also required.")
    return gate
