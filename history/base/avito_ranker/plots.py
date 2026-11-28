"""Compact offline plots from the same JSONL stream used by TensorBoard."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _lines(frame, axis, columns, title):
    for column in columns:
        values = frame[column].dropna()
        axis.plot(values.index, values, label=column.split("/", 1)[-1])
    axis.set(title=title, xlabel="Optimizer step")
    axis.grid(alpha=0.2)
    if columns:
        axis.legend(fontsize=8)


def _heatmap(frame, axis, prefix, title):
    columns = [column for column in frame if column.startswith(prefix)]
    if not columns:
        axis.set(title=title)
        axis.text(0.5, 0.5, "No diagnostics yet", ha="center", transform=axis.transAxes)
        return
    subset = frame[columns].dropna(how="all")
    values = np.log10(subset.to_numpy().T.clip(min=1e-12))
    view = axis.imshow(values, aspect="auto", interpolation="nearest", cmap="viridis")
    axis.set_yticks(
        range(len(columns)), [name.removeprefix(prefix) for name in columns], fontsize=8
    )
    ticks = np.unique(np.linspace(0, len(subset) - 1, min(5, len(subset))).astype(int))
    axis.set_xticks(ticks, subset.index[ticks])
    axis.set(title=title, xlabel="Optimizer step")
    axis.figure.colorbar(view, ax=axis, label="log10", fraction=0.025)


def plot_training(run_dir, save=True):
    run_dir = Path(run_dir)
    records = [
        json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line
    ]
    frame = pd.DataFrame(records).groupby("step").last().sort_index()
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
    _lines(
        frame,
        axes[0, 0],
        [c for c in ("train/loss", "validation/loss") if c in frame],
        "Listwise CE",
    )
    _lines(
        frame,
        axes[0, 1],
        [
            c
            for c in (
                "validation/ndcg",
                "validation/ndcg_at_10",
                "validation/ndcg_at_30",
            )
            if c in frame
        ],
        "Validation NDCG · development proxy",
    )
    _heatmap(frame, axes[1, 0], "gradient_rms/", "Gradient RMS by block · before clipping")
    _heatmap(frame, axes[1, 1], "update_to_weight/", "Actual update / parameter norm")
    alignment = [
        c for c in frame if c.startswith("alignment_microbatch/") and c.endswith("/cosine")
    ]
    _lines(frame, axes[2, 0], alignment, "Shared gradients · one sampled microbatch")
    axes[2, 0].axhline(0, color="black", linewidth=0.8)
    axes[2, 0].set_ylim(-1.05, 1.05)
    gates = [c for c in frame if c.endswith("/gate_saturation")]
    _lines(frame, axes[2, 1], gates, "Fraction of gates below .05 or above .95")
    if save:
        fig.savefig(run_dir / "training_diagnostics.png", dpi=160)
    return fig
