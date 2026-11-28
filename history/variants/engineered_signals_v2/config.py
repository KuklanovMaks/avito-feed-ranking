"""Architecture and the initial, deliberately untuned training recipe."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    width: int = 256
    heads: int = 8
    history_layers: int = 4
    candidate_layers: int = 2
    ffn_width: int = 1024
    max_history: int = 256
    dropout: float = 0.1
    ple_width: int = 16
    ple_bins: int = 32
    numeric_hidden: int = 256
    numeric_width: int = 128
    head_hidden: tuple[int, ...] = (256, 128)
    local_skip: bool = False
    event_summary: bool = False
    drop_f4: bool = False
    vector_norms: bool = False
    exposure_features: bool = False
    recent_category: bool = False
    target_prior_mode: str = "none"
    engineered_mode: str = "none"

    def __post_init__(self):
        if self.engineered_mode not in (
            "none",
            "history",
            "context",
            "metadata",
            "joint",
        ):
            raise ValueError(
                "Engineered mode must be none, history, context, metadata or joint."
            )
        if self.target_prior_mode not in ("none", "exposure", "outcomes"):
            raise ValueError("Target-prior mode must be none, exposure or outcomes.")
        if self.vector_norms or self.exposure_features or self.recent_category:
            raise ValueError(
                "Legacy norm, exposure and recent-category branches stay disabled."
            )
        if self.width <= 0 or self.heads <= 0 or self.width % self.heads:
            raise ValueError("Model width must be positive and divisible by heads.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")
        if (
            not isinstance(self.history_layers, int)
            or isinstance(self.history_layers, bool)
            or self.history_layers < 0
        ):
            raise ValueError("History depth must be a nonnegative integer.")
        if any(
            not isinstance(flag, bool)
            for flag in (
                self.local_skip,
                self.event_summary,
                self.drop_f4,
                self.vector_norms,
                self.exposure_features,
                self.recent_category,
            )
        ):
            raise ValueError("Feature experiment flags must be booleans.")
        if (
            min(
                self.candidate_layers,
                self.ffn_width,
                self.ple_width,
                self.ple_bins,
                self.numeric_hidden,
                self.numeric_width,
            )
            <= 0
        ):
            raise ValueError("Layer counts and embedding dimensions must be positive.")
        if not self.head_hidden or any(
            not isinstance(width, int) or isinstance(width, bool) or width <= 0
            for width in self.head_hidden
        ):
            raise ValueError("Head hidden widths must be positive integers.")
        if any(
            not isinstance(width, int) or isinstance(width, bool)
            for width in (self.numeric_hidden, self.numeric_width)
        ):
            raise ValueError("Numeric hidden and output widths must be integers.")
        if self.max_history != 256:
            raise ValueError(
                "The supplied history contract uses 256 ordinal positions."
            )


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: float = 3.0
    schedule_epochs: float = 3.0
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1e-8
    grad_clip: float = 1.0
    logical_batch: int = 128
    micro_batch: int = 32
    attention_budget: int = 12_000_000
    workers: int = 4
    prefetch_factor: int = 2
    bf16: bool = True
    validate_every_steps: int = 1000
    log_every: int = 50
    diagnostics_every: int = 500
    conflict_every: int = 1000
    checkpoint_every: int = 1000
    tensorboard: bool = True
    clearml_project: str | None = None
    clearml_task: str = "feed-ranker-v1"
    exposure_index_sha256: str = ""

    def __post_init__(self):
        if not isinstance(self.exposure_index_sha256, str) or (
            self.exposure_index_sha256
            and (
                len(self.exposure_index_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.exposure_index_sha256)
            )
        ):
            raise ValueError(
                "Exposure index identity must be empty or a lowercase SHA256"
            )

        if self.epochs <= 0 or self.schedule_epochs <= 0:
            raise ValueError("Epoch count and LR schedule horizon must be positive.")
        if not 0 <= self.min_lr_ratio <= 1 or not 0 <= self.warmup_fraction < 1:
            raise ValueError("Invalid LR floor or warmup fraction.")
        positive = (
            self.learning_rate,
            self.adam_epsilon,
            self.grad_clip,
            self.logical_batch,
            self.micro_batch,
            self.attention_budget,
            self.prefetch_factor,
            self.validate_every_steps,
            self.log_every,
            self.diagnostics_every,
            self.conflict_every,
            self.checkpoint_every,
        )
        if min(positive) <= 0 or self.workers < 0 or self.weight_decay < 0:
            raise ValueError(
                "Learning/batch/interval values must be positive; workers and decay nonnegative."
            )
        if any(not 0 <= beta < 1 for beta in self.betas) or len(self.betas) != 2:
            raise ValueError("AdamW requires two beta values in [0, 1).")

    def to_dict(self) -> dict:
        return asdict(self)
