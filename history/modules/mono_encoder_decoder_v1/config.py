"""Serializable contract for the standalone history/candidate ranker."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MonoConfig:
    width: int = 256
    heads: int = 8
    history_layers: int = 2
    candidate_layers: int = 4
    ffn_width: int = 1024
    max_history: int = 256
    dropout: float = 0.1
    ple_width: int = 16
    numeric_hidden: int = 512
    numeric_width: int = 256
    event_summary: bool = True
    drop_f4: bool = False
    history_readout: str = "global"
    history_input_normalization: bool = True
    feature_schema: str = "mono-history213-query256-head1753-v2"

    def __post_init__(self):
        dimensions = (
            self.width,
            self.heads,
            self.history_layers,
            self.candidate_layers,
            self.ffn_width,
            self.max_history,
            self.ple_width,
            self.numeric_hidden,
            self.numeric_width,
        )
        if dimensions != (256, 8, 2, 4, 1024, 256, 16, 512, 256):
            raise ValueError("This version implements the fixed 213/256/1753 design.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")
        if not self.event_summary or self.drop_f4 or self.history_readout != "global":
            raise ValueError("The declared global-memory feature recipe changed.")
        if not self.history_input_normalization:
            raise ValueError(
                "History token scale normalization is part of this recipe."
            )
        if self.feature_schema != "mono-history213-query256-head1753-v2":
            raise ValueError("Unsupported feature schema.")

    def to_dict(self):
        return asdict(self)
