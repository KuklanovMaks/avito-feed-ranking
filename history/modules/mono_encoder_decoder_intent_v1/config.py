"""Prefix-protected history with ordinary candidate-specific global retrieval."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MonoConfig:
    width: int = 512
    heads: int = 8
    history_layers: int = 2
    candidate_layers: int = 4
    ffn_width: int | None = None
    max_history: int = 256
    dropout: float = 0.1
    ple_width: int = 16
    numeric_hidden: int = 512
    numeric_width: int = 256
    event_summary: bool = True
    drop_f4: bool = False
    history_readout: str = "global"
    history_encoding: str = "newest_first_prefix"
    history_repeat: str = "prefix_embedding_address"
    history_input_normalization: bool = True
    feature_schema: str | None = None

    def __post_init__(self):
        if type(self.width) is not int or self.width not in (256, 512):
            raise ValueError("Supported model widths are exactly 256 and 512.")
        if self.ffn_width is None:
            object.__setattr__(self, "ffn_width", 4 * self.width)
        dimensions = (
            self.heads,
            self.history_layers,
            self.candidate_layers,
            self.ffn_width,
            self.max_history,
            self.ple_width,
            self.numeric_hidden,
            self.numeric_width,
        )
        if any(type(value) is not int for value in dimensions) or dimensions != (
            8,
            2,
            4,
            4 * self.width,
            256,
            16,
            512,
            256,
        ):
            raise ValueError(
                "Keep eight heads, two history/four candidate layers, FFN4d and the original numeric encoder."
            )
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")
        if not self.event_summary or self.drop_f4 or self.history_readout != "global":
            raise ValueError("The declared global-memory feature recipe changed.")
        if (
            self.history_encoding != "newest_first_prefix"
            or self.history_repeat != "prefix_embedding_address"
        ):
            raise ValueError(
                "Protected history requires prefix-local inputs and attention."
            )
        if not self.history_input_normalization:
            raise ValueError(
                "History token scale normalization is part of this recipe."
            )
        expected_schema = (
            f"mono-prefix-address213-query{self.width}-head{self.head_input_width}-v1"
        )
        if self.feature_schema is None:
            object.__setattr__(self, "feature_schema", expected_schema)
        elif self.feature_schema != expected_schema:
            raise ValueError(
                "Feature schema must describe the selected width and head input."
            )

    @property
    def query_widths(self):
        return self.width // 2, 3 * self.width // 8, self.width // 8

    @property
    def numeric_input_width(self):
        return 23 * self.ple_width + 30 + 32 + 32

    @property
    def head_input_width(self):
        # decoded + local + numeric + x0 + semantic + evidence + geometry + norms
        return (
            2 * self.width
            + self.numeric_width
            + self.numeric_input_width
            + 512
            + 6
            + 3
            + 2
        )

    def to_dict(self):
        return asdict(self)
