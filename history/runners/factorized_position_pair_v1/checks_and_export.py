"""Bounded CUDA equivalence gate and explicit relevance-only checkpoint export."""

import copy
import hashlib
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import torch
from common import fresh_model, sha
from loss_trainer import LossTrainer
from position_data import position_loader
from position_runtime import position_runtime
from position_trainer import PositionTrainer, same_rng
from provenance import END, MODE, START

from avito_ranker.checkpoint import (
    read_checkpoint,
    restore_rng,
    rng_state,
    save_checkpoint,
)
from avito_ranker.config import TrainConfig
from avito_ranker.features import prepare_batch
from avito_ranker.model import FeedRanker


def tensor_state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name == "position_bias":
            continue
        digest.update(name.encode())
        value = value.detach().cpu().contiguous()
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class TraceLoader:
    def __init__(self, loader):
        self.loader, self.digest = loader, hashlib.sha256()

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for batch in self.loader:
            for name, value in sorted(batch.items()):
                if name == "observed_pos":
                    continue
                self.digest.update(name.encode())
                self.digest.update(
                    value.numpy().tobytes()
                    if torch.is_tensor(value)
                    else str(value).encode()
                )
            yield batch


class MemoryLogger:
    def __init__(self):
        self.rows = []

    def scalars(self, values, step):
        self.rows.append(
            {"step": step, **{key: float(value) for key, value in values.items()}}
        )


class SmokePositionTrainer(PositionTrainer):
    """Inherited parent artifacts are allowed; never persist smoke-updated weights."""

    def _save(self, name):
        if self.step > START:
            raise RuntimeError("Discarded treatment smoke cannot save trained weights.")
        return super()._save(name)


class SmokeLoader:
    def __init__(self, loader):
        self.loader, self.first_batch = loader, None

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for batch in self.loader:
            if self.first_batch is None:
                self.first_batch = batch
            yield batch


def exercise_position_smoke(trainer, loader, store, require_cuda=True):
    """Two original logical groups through the native treatment loop, then no-pos eval."""
    from loss_runtime import GroupCheckedLoader

    if (trainer.step, trainer.epoch, trainer.next_group, trainer.seen_feeds) != (
        START,
        2,
        0,
        6302402,
    ):
        raise ValueError("Treatment smoke must start at the exact epoch2 cursor.")
    if require_cuda and (
        trainer.device.type != "cuda"
        or not trainer.amp
        or not all(g.get("fused") is True for g in trainer.optimizer.param_groups)
    ):
        raise ValueError("Treatment smoke requires native CUDA BF16 and fused AdamW.")
    bias = trainer.model.position_bias
    if bias in trainer.optimizer.state or not torch.equal(bias, torch.zeros_like(bias)):
        raise ValueError("Treatment smoke requires zero bias and a fresh AdamW state.")
    trainer.config = replace(
        trainer.config, diagnostics_every=1, conflict_every=1, log_every=1
    )
    trainer.logger = MemoryLogger()
    trainer.model.train()
    loader.batch_sampler.set_epoch(2, 0)
    observed = SmokeLoader(GroupCheckedLoader(loader))
    records, previous_bias = [], bias.detach().clone()

    def after_step(optimizer, _args, _kwargs):
        nonlocal previous_bias
        group = optimizer.param_groups[2]
        gradient = bias.grad
        state = optimizer.state.get(bias, {})
        if (
            gradient is None
            or not torch.isfinite(gradient).all()
            or not torch.isfinite(bias).all()
        ):
            raise FloatingPointError(
                "Treatment bias gradient/update is absent or nonfinite."
            )
        if (
            group["weight_decay"] != 0
            or group["lr"] != 10 * optimizer.param_groups[0]["lr"]
            or any(
                key not in state or not torch.isfinite(state[key]).all()
                for key in ("step", "exp_avg", "exp_avg_sq")
            )
        ):
            raise ValueError(
                "Treatment bias AdamW state or effective group LR is invalid."
            )
        records.append(
            {
                "bias_gradient_norm_after_global_clip": float(gradient.float().norm()),
                "bias_update_norm": float(
                    (bias.detach() - previous_bias).float().norm()
                ),
                "base_lr": optimizer.param_groups[0]["lr"],
                "bias_lr": group["lr"],
                "bias_adam_step": float(state["step"]),
                "bias_values": bias.detach().cpu().tolist(),
            }
        )
        previous_bias = bias.detach().clone()

    handle = trainer.optimizer.register_step_post_hook(after_step)
    progress = SimpleNamespace(
        update=lambda *_: None, set_postfix=lambda *_args, **_kwargs: None
    )
    try:
        trainer._train_epoch(
            observed, store, 3151201, START + 2, 4477, None, None, progress
        )
    finally:
        handle.remove()
    logical = loader.batch_sampler.logical_batch
    if (
        (trainer.step, trainer.epoch, trainer.next_group, trainer.seen_feeds)
        != (START + 2, 2, 2, 6302402 + 2 * logical)
        or len(records) != 2
        or [r["bias_adam_step"] for r in records] != [1.0, 2.0]
        or not any(r["bias_gradient_norm_after_global_clip"] > 0 for r in records)
        or not any(r["bias_update_norm"] > 0 for r in records)
    ):
        raise ValueError(
            "Treatment smoke did not produce two finite updates and a nonzero bias change."
        )
    raw = observed.first_batch
    if "observed_pos" not in raw or not torch.equal(
        raw["observed_pos"] >= 0, raw["candidate_mask"]
    ):
        raise ValueError("Treatment smoke did not receive aligned supplied positions.")
    prepared = prepare_batch(raw, store)
    absent = {key: value for key, value in prepared.items() if key != "observed_pos"}
    changed = {
        **prepared,
        "observed_pos": torch.where(
            prepared["candidate_mask"], prepared["observed_pos"] + 1, -1
        ),
    }
    trainer.model.eval()
    trainer.model.diagnostics(False)
    with torch.no_grad(), trainer._autocast():
        expected = trainer.model(absent)
        with position_runtime(trainer.model, trainer.optimizer, "position_ce"):
            without_position = trainer.model(absent)
            changed_position = trainer.model(changed)
    if not torch.equal(expected, without_position) or not torch.equal(
        expected, changed_position
    ):
        raise ValueError("Relevance-only evaluation depends on training positions.")
    return {
        "status": "passed",
        "updates": 2,
        "logical_batch": logical,
        "supplied_position_alignment_verified": True,
        "finite_bias_gradient_and_update": True,
        "nonzero_bias_gradient_and_update": True,
        "fresh_bias_adam_steps": [1, 2],
        "lr_multiplier": 10,
        "weight_decay": 0,
        "bf16": trainer.amp,
        "fused_adamw": trainer.optimizer.param_groups[2].get("fused") is True,
        "eval_without_position_exact": True,
        "eval_changed_position_exact": True,
        "validation_metric_computed": False,
        "persisted_trained_checkpoint": False,
        "records": records,
        "scope": "Discarded treatment smoke, separate from exact CE-control parity.",
    }


def cuda_treatment_smoke(ctx, identity, parent, output, sidecar, generator_state):
    saved = read_checkpoint(parent)
    config = TrainConfig(**saved["metadata"]["training"])
    del saved
    model, _ = fresh_model(ctx, MODE)
    trainer = SmokePositionTrainer(
        model,
        ctx.knots,
        output / "position_smoke",
        config=config,
        campaign_sha=ctx.identity_sha,
        position_identity=identity,
        arm="position_ce",
    )
    trainer.data_signature = copy.deepcopy(identity["parent_metadata"]["data"])
    trainer._resume(parent, extend_to_epochs=3)
    loader = position_loader(ctx.loaders["train"], sidecar)
    loader.generator.set_state(generator_state)
    result = exercise_position_smoke(trainer, loader, ctx.stores["train"])
    del trainer, model
    torch.cuda.empty_cache()
    return result


@contextmanager
def capture_unclipped(model, records):
    """Preflight only: hash actual accumulated common gradients immediately before clipping."""
    original = torch.nn.utils.clip_grad_norm_

    def capture(parameters, *args, **kwargs):
        digest = hashlib.sha256()
        for name, parameter in sorted(model.named_parameters()):
            if name == "position_bias" or parameter.grad is None:
                continue
            digest.update(name.encode())
            gradient = parameter.grad.detach().cpu().contiguous()
            digest.update(gradient.reshape(-1).view(torch.uint8).numpy().tobytes())
        records.append(digest.hexdigest())
        return original(parameters, *args, **kwargs)

    torch.nn.utils.clip_grad_norm_ = capture
    try:
        yield
    finally:
        torch.nn.utils.clip_grad_norm_ = original


def cuda_control_parity(ctx, identity, parent, output, sidecar):
    """Three real logical groups through the unchanged loop; no production update."""
    from position_runtime import named_optimizer_state

    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError(
            "CUDA parity requires explicitly controlled deterministic kernels."
        )
    parent_saved = read_checkpoint(parent)
    config = TrainConfig(**parent_saved["metadata"]["training"])
    del parent_saved
    initial_generator_state = ctx.loaders["train"].generator.get_state().clone()
    positional = position_loader(ctx.loaders["train"], sidecar)
    results, rngs = [], []
    control_identity = {**identity, "train_scale": {"scale": 0.8834557980370926}}
    for variant, loader in (
        ("ordinary_ce", ctx.loaders["train"]),
        ("wrapped_ce", positional),
    ):
        model, _ = fresh_model(ctx, MODE)
        options = {"config": config, "campaign_sha": ctx.identity_sha}
        trainer = (
            LossTrainer(
                model,
                ctx.knots,
                output / variant,
                loss_identity=control_identity,
                arm="ce",
                **options,
            )
            if variant == "ordinary_ce"
            else PositionTrainer(
                model,
                ctx.knots,
                output / variant,
                position_identity=identity,
                arm="ce",
                **options,
            )
        )
        trainer.data_signature = copy.deepcopy(identity["parent_metadata"]["data"])
        trainer._resume(parent, extend_to_epochs=3)
        # Diagnostics are deliberately exercised on every preflight update, in both arms.
        trainer.config = replace(
            trainer.config, diagnostics_every=1, conflict_every=1, log_every=1
        )
        trainer.logger = MemoryLogger()
        trainer.model.train()
        loader.batch_sampler.set_epoch(2, 0)
        trace = TraceLoader(loader)
        progress = SimpleNamespace(
            update=lambda *_: None, set_postfix=lambda *_args, **_kwargs: None
        )
        unclipped = []
        with capture_unclipped(trainer.model, unclipped):
            trainer._train_epoch(
                trace,
                ctx.stores["train"],
                3151201,
                START + 3,
                4477,
                None,
                None,
                progress,
            )
        if len(unclipped) != 3 or trainer.step != START + 3:
            raise ValueError(
                "CUDA parity did not consume exactly three optimizer groups."
            )
        results.append(
            {
                "weights": tensor_state_digest(trainer.model),
                "optimizer": named_optimizer_state(
                    trainer.model, trainer.optimizer, exclude_bias=True
                ),
                "input_stream": trace.digest.hexdigest(),
                "unclipped_common_gradient_sha256": unclipped,
                "clip_norms": [
                    row["optimizer/gradient_norm_before_clip"]
                    for row in trainer.logger.rows
                ],
                "cursor": [
                    trainer.step,
                    trainer.epoch,
                    trainer.next_group,
                    trainer.seen_feeds,
                ],
            }
        )
        rngs.append(rng_state())
        del trainer, model
        torch.cuda.empty_cache()
    if results[0] != results[1] or not same_rng(rngs[0], rngs[1]):
        raise ValueError(
            "Actual-parent CUDA control update parity failed; existing CE control cannot be reused."
        )
    treatment_smoke = cuda_treatment_smoke(
        ctx, identity, parent, output, sidecar, initial_generator_state
    )
    return {
        "status": "passed",
        "updates": 3,
        "logical_batch": 352,
        "micro_batch_max": 128,
        "bf16": config.bf16,
        "fused_adamw": True,
        "controlled_kernels": True,
        "unclipped_common_gradients_exact": True,
        "exact_named_optimizer_weights_rng_input_clip_cursor_parity": True,
        "parent_sha256": identity["parent_sha256"],
        "source_sha256": identity["source_sha256"],
        "runner_sha256": identity["runner_sha256"],
        "sidecar": identity["sidecar"],
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "treatment_smoke": treatment_smoke,
        "comparison": "Existing LossTrainer ordinary CE versus wrapped CE; three real train groups, diagnostics/conflicts every preflight step. Controlled-kernel equivalence, not bitwise repeatability of native production runs. Production determinism remains unchanged.",
    }


def export_relevance(trainer, prepared_batch):
    from preflight import shared_summary_eval

    destination = trainer.run_dir / "relevance_only.pt"
    if destination.exists() or (
        trainer.mirror_dir and (trainer.mirror_dir / destination.name).exists()
    ):
        raise FileExistsError("Relevance-only export is immutable and already exists.")
    endpoint = (END, 3, 0, 3 * 3151201)
    if (
        trainer.step,
        trainer.epoch,
        trainer.next_group,
        trainer.seen_feeds,
    ) != endpoint:
        raise ValueError("Relevance export requires the exact full epoch3 endpoint.")
    last_path = trainer.run_dir / "last.pt"
    last = read_checkpoint(last_path)
    if (
        last["step"],
        last["epoch"],
        last["next_group"],
        last["seen_feeds"],
    ) != endpoint:
        raise ValueError("Saved last.pt is not the exact export endpoint.")
    live = trainer.model.state_dict()
    if (
        set(live) != set(last["model"])
        or any(
            not torch.equal(value.detach().cpu(), last["model"][key])
            for key, value in live.items()
        )
        or last["metadata"]["position_pair"] != trainer._metadata()["position_pair"]
    ):
        raise ValueError(
            "Current model or position lineage differs from saved last.pt."
        )
    del last
    state = rng_state()
    was_training = trainer.model.training
    try:
        plain = FeedRanker(trainer.knots, trainer.model.config).to(trainer.device)
        weights = {
            key: value
            for key, value in trainer.model.state_dict().items()
            if key != "position_bias"
        }
        plain.load_state_dict(weights, strict=True)
        plain.eval()
        trainer.model.eval()
        batch = {
            key: value for key, value in prepared_batch.items() if key != "observed_pos"
        }
        captured = []
        with torch.no_grad(), trainer._autocast():
            with shared_summary_eval(trainer.model, captured):
                original = trainer.model(batch)
            with shared_summary_eval(plain, captured, replay=True):
                exported = plain(batch)
            native_exported = plain(batch)
        if not torch.equal(original, exported):
            raise ValueError("Relevance-only export changed exact eval scores.")
        metadata = trainer._metadata()
        metadata["trainable_parameters"] = sum(p.numel() for p in plain.parameters())
        metadata["position_pair"] = {
            **metadata["position_pair"],
            "extra_state_keys": [],
            "optimizer_groups": None,
            "artifact_kind": "fixed_endpoint_relevance_only_export",
            "runtime": "No hooks; original FeedRanker scoring only.",
            "exported_from_last_sha256": sha(trainer.run_dir / "last.pt"),
        }
        payload = {
            "model": {
                key: value.detach().cpu() for key, value in plain.state_dict().items()
            },
            "knots": trainer.knots,
            "metadata": metadata,
            "step": END,
            "inference_only": True,
        }
        save_checkpoint(payload, destination, trainer.mirror_dir)
        if trainer.mirror_dir and sha(destination) != sha(
            trainer.mirror_dir / destination.name
        ):
            raise ValueError("Relevance export local/Drive SHA differs.")
        return {
            "sha256": sha(destination),
            "strict_original_model_load": True,
            "exact_weights_bound_to_last": True,
            "exact_eval_score_parity_with_shared_summary": True,
            "native_eval_max_abs_delta": float(
                (original - native_exported).abs().max()
            ),
            "limitation": "Shared no-grad summary isolates export identity from known CUDA scatter-add nondeterminism; native kernels are not changed.",
        }
    finally:
        trainer.model.train(was_training)
        restore_rng(state)
