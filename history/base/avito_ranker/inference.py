"""Streaming prediction, followed by explicit key alignment to the supplied template."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .checkpoint import read_checkpoint
from .config import ModelConfig
from .data import feed_progress
from .features import prepare_batch
from .model import FeedRanker


def load_ranker(checkpoint, device="cuda"):
    saved = read_checkpoint(checkpoint)
    model = FeedRanker(saved["knots"], ModelConfig(**saved["metadata"]["model"]))
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    return model


@torch.no_grad()
def predict(model, loader, store, output_path, sample_submission, bf16=True):
    """Keep every pair and FP32 score. No label-dependent filtering or rounding."""
    output_path = Path(output_path)
    store.validate_dataset(loader.dataset)
    if output_path.exists():
        raise FileExistsError(output_path)
    feeds, items, predictions = [], [], []
    model.eval()
    model.diagnostics(False)
    for batch in feed_progress(loader, "Predict"):
        b = prepare_batch(batch, store)
        with torch.autocast(
            device_type=store.device.type,
            dtype=torch.bfloat16,
            enabled=bf16 and store.device.type == "cuda",
        ):
            scores = model(b)
        mask = b["candidate_mask"]
        if not torch.isfinite(scores[mask]).all():
            raise FloatingPointError("Nonfinite prediction score.")
        feeds.append(b["feed_id"][:, None].expand_as(scores)[mask].cpu().numpy())
        items.append(b["item_id"][mask].cpu().numpy())
        predictions.append(scores[mask].float().cpu().numpy())
    predicted = pa.table(
        {
            "feed_id": np.concatenate(feeds).astype(np.int32),
            "item_id": np.concatenate(items).astype(np.int32),
            "score": np.concatenate(predictions).astype(np.float32),
        }
    )
    template = pq.read_table(sample_submission, columns=["feed_id", "item_id"])
    # Lexicographic sorting checks exact keys without an accidental many-to-many join.
    p_feed, p_item = predicted["feed_id"].to_numpy(), predicted["item_id"].to_numpy()
    t_feed, t_item = template["feed_id"].to_numpy(), template["item_id"].to_numpy()
    p_order, t_order = np.lexsort((p_item, p_feed)), np.lexsort((t_item, t_feed))
    if len(p_order) != len(t_order) or not (
        np.array_equal(p_feed[p_order], t_feed[t_order])
        and np.array_equal(p_item[p_order], t_item[t_order])
    ):
        raise ValueError("Predicted keys differ from sample_submission.")
    if len(p_order) > 1 and np.any(
        (np.diff(p_feed[p_order]) == 0) & (np.diff(p_item[p_order]) == 0)
    ):
        raise ValueError("Duplicate (feed_id, item_id) keys need an explicit submission contract.")
    aligned = np.empty(len(t_order), dtype=np.float32)
    aligned[t_order] = predicted["score"].to_numpy()[p_order]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        template.append_column("score", pa.array(aligned)),
        output_path,
        compression="zstd",
    )
    return output_path
