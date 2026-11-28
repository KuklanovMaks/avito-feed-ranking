"""Five immutable past-item statistics enter only the original FP32 scoring head."""

import copy

import torch
from torch.nn import functional as F

from avito_ranker import FeedRanker, ModelConfig, TrainConfig
from avito_ranker.trainer import _optimizer

PARAMETER = "prior_to_head"


class PriorHeadRanker(FeedRanker):
    def __init__(self, knots, config, *, arm, feature_contract):
        if arm not in ("none", "outcomes") or not feature_contract:
            raise ValueError("Explicit arm and immutable prior contract are required.")
        if (
            config.signal_mode != "factorized_history"
            or config.routing_mode != "late_compact"
            or config.head_hidden[0] != 512
        ):
            raise ValueError(
                "This adapter requires the selected512-wide late scoring head."
            )
        super().__init__(knots, config)
        self.prior_to_head = torch.nn.Parameter(torch.zeros(512, 5))
        self.prior_arm, self.feature_contract = arm, feature_contract
        self._inside_prior_forward = False

    def forward(self, batch, return_taps=False):
        prior = batch.get("prior5")
        mask = batch["candidate_mask"]
        if batch.get("prior5_contract") != self.feature_contract or prior is None:
            raise ValueError(
                "Prior-enabled inference/training requires bound five-column features."
            )
        if (
            prior.shape != (*mask.shape, 5)
            or prior.dtype != torch.float32
            or prior.device != mask.device
        ):
            raise ValueError(
                "Prior inputs must be aligned FP32[B,M,5] on the batch device."
            )
        if self.prior_arm == "none":
            # Exact no-op: the unused zero tensor retains empty Adam state. Do not
            # perturb native clipping reductions with an artificial zero gradient.
            return super().forward(batch, return_taps=return_taps)
        if self._inside_prior_forward:
            raise RuntimeError(
                "Concurrent/reentrant use of this adapter is unsupported."
            )
        prior = prior.masked_fill(~mask[..., None], 0)

        def add_prior(module, inputs, output):
            with torch.autocast(device_type=output.device.type, enabled=False):
                if output.dtype != torch.float32:
                    raise ValueError(
                        "The native scoring-head precision contract changed."
                    )
                return output + F.linear(prior, self.prior_to_head)

        self._inside_prior_forward = True
        handle = self.head[0].register_forward_hook(add_prior)
        try:
            return super().forward(batch, return_taps=return_taps)
        finally:
            handle.remove()
            self._inside_prior_forward = False


class PriorLoader:
    """CPU lookup before the UNCHANGED prepare_batch; all candidates retained."""

    def __init__(self, loader, index, split, builder, feature_contract):
        if split not in ("train", "val", "test"):
            raise ValueError("Explicit split required.")
        if index is None or not feature_contract:
            raise ValueError(
                "A bound immutable index is mandatory; no zero-prior fallback."
            )
        self.loader, self.index, self.split = loader, index, split
        self.builder, self.feature_contract = builder, feature_contract

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for batch in self.loader:
            # Legacy index calls the frozen train-only mode 'val', including test.
            values = self.builder(
                batch, self.index, "train" if self.split == "train" else "val"
            )
            yield {**batch, "prior5": values, "prior5_contract": self.feature_contract}


def optimizer_names(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    groups = []
    for live, saved in zip(
        optimizer.param_groups, optimizer.state_dict()["param_groups"]
    ):
        groups.append(
            dict(zip(saved["params"], (names[id(p)] for p in live["params"])))
        )
    if sum(map(len, groups)) != len(names):
        raise ValueError("Every model parameter must belong to exactly one Adam group.")
    return groups


def migrate(saved, arm, feature_contract, adapter_sha):
    """Copy every common state by name; new Adam state remains genuinely absent."""
    config = ModelConfig(**saved["metadata"]["model"])
    training = TrainConfig(**saved["metadata"]["training"])
    with torch.random.fork_rng(devices=[]):
        original = FeedRanker(saved["knots"], config)
        original.load_state_dict(saved["model"], strict=True)
        model = PriorHeadRanker(
            saved["knots"], config, arm=arm, feature_contract=feature_contract
        )
        old_opt = _optimizer(original, training, torch.device("cpu"))
        new_opt = _optimizer(model, training, torch.device("cpu"))
    old_names, new_names = (
        optimizer_names(original, old_opt),
        optimizer_names(model, new_opt),
    )
    state = model.state_dict()
    if set(state) - set(saved["model"]) != {PARAMETER} or set(saved["model"]) - set(
        state
    ):
        raise ValueError("Unexpected model-state migration beyond one512x5 tensor.")
    for name, value in saved["model"].items():
        if state[name].shape != value.shape or state[name].dtype != value.dtype:
            raise ValueError(f"Common state changed shape/dtype: {name}")
        state[name] = value.clone()
    old_states = saved["optimizer"]
    if len(old_states["param_groups"]) != len(old_names) or len(new_names) != len(
        old_names
    ):
        raise ValueError("Adam group topology changed.")
    known_ids = {key for group in old_names for key in group}
    if not set(old_states["state"]).issubset(known_ids):
        raise ValueError("Unbound saved Adam state.")
    optimizer = {"state": {}, "param_groups": []}
    common_entries = 0
    old_parameters = dict(original.named_parameters())
    for group_index, (old, new) in enumerate(zip(old_names, new_names)):
        group = copy.deepcopy(old_states["param_groups"][group_index])
        if group["params"] != list(old):
            raise ValueError(
                "Saved IDs do not match the pinned original optimizer layout."
            )
        by_name = {name: key for key, name in old.items()}
        if set(new.values()) - set(old.values()) - {PARAMETER} or set(
            old.values()
        ) - set(new.values()):
            raise ValueError("A common parameter changed Adam group.")
        group["params"] = list(new)
        optimizer["param_groups"].append(group)
        for new_id, name in new.items():
            if name == PARAMETER:
                continue
            old_id = by_name[name]
            if old_id not in old_states["state"]:
                continue
            moments = old_states["state"][old_id]
            if (
                set(moments) != {"step", "exp_avg", "exp_avg_sq"}
                or moments["step"].numel() != 1
                or not 0 <= float(moments["step"]) <= saved["step"]
            ):
                raise ValueError(f"Invalid native Adam state: {name}")
            for key in ("exp_avg", "exp_avg_sq"):
                value = moments[key]
                if (
                    value.shape != old_parameters[name].shape
                    or value.dtype != old_parameters[name].dtype
                    or not value.isfinite().all()
                ):
                    raise ValueError(f"Invalid native Adam moment: {name}/{key}")
            optimizer["state"][new_id] = copy.deepcopy(moments)
            common_entries += 1
    result = copy.deepcopy(saved)
    result.update(model=state, optimizer=optimizer)
    if result["best_model"] is not None:
        if set(result["best_model"]) != set(saved["model"]):
            raise ValueError(
                "Inherited best state does not match the parent architecture."
            )
        result["best_model"][PARAMETER] = torch.zeros_like(state[PARAMETER])
    result["metadata"]["trainable_parameters"] += 2560
    result["metadata"]["prior_head"] = {
        "schema": "factorized-prior-head-v1",
        "arm": arm,
        "feature_contract": feature_contract,
        "adapter_sha256": adapter_sha,
        "parent_step": 26859,
        "end_step": 35812,
        "new_parameters": 2560,
        "inherited_best_zero_prior": True,
    }
    return result, {
        "common_adam_entries": common_entries,
        "added_parameters": 2560,
        "new_adam_state_empty": True,
        "common_state_copied_by_name": True,
        "caller_cpu_rng_preserved": True,
    }


def inference_model(saved, feature_contract, adapter_sha):
    """Mandatory explicit adapter: loading into the old class fails strict state load."""
    metadata = saved["metadata"]["prior_head"]
    if (
        metadata["feature_contract"] != feature_contract
        or metadata["adapter_sha256"] != adapter_sha
    ):
        raise ValueError(
            "Inference requires the trained adapter and exact immutable prior index."
        )
    model = PriorHeadRanker(
        saved["knots"],
        ModelConfig(**saved["metadata"]["model"]),
        arm=metadata["arm"],
        feature_contract=feature_contract,
    )
    model.load_state_dict(saved["model"], strict=True)
    return model


def trainer_type():
    from training import SignalTrainer

    from avito_ranker.checkpoint import read_checkpoint

    class PriorTrainer(SignalTrainer):
        def __init__(self, *args, migrated_metadata, pair_identity, **kwargs):
            self.migrated_metadata, self.pair_identity = (
                copy.deepcopy(migrated_metadata),
                pair_identity,
            )
            super().__init__(*args, **kwargs)

        def _metadata(self):
            return {
                **super()._metadata(),
                "loss_pair": self.migrated_metadata["loss_pair"],
                "prior_head": self.migrated_metadata["prior_head"],
                "prior_pair": self.pair_identity,
            }

        def _resume(self, path, extend_to_epochs=None):
            saved = read_checkpoint(path)
            if (
                saved["metadata"] != self.migrated_metadata
                or (saved["step"], saved["epoch"], saved["next_group"]) != (26859, 3, 0)
                or extend_to_epochs != 4
            ):
                raise ValueError(
                    "Only the explicitly migrated original CE3 parent may start this arm."
                )
            del saved
            super()._resume(path, extend_to_epochs=extend_to_epochs)

    return PriorTrainer
