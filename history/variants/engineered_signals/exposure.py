"""Immutable, target-free candidate exposure counts strictly before the query time."""

import hashlib
import json
from pathlib import Path

import numpy as np


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_digest(directory):
    return file_digest(Path(directory) / "manifest.json")


def query_keys(keys, item_ids, timestamps, mask):
    """Return log1p(count), log1p(first-observed age in hours), and seen."""
    ids = np.asarray(item_ids, dtype=np.int64)
    times = np.asarray(timestamps, dtype=np.int64)
    valid = np.asarray(mask, dtype=bool) & (ids > 0)
    if ids.ndim != 2 or times.shape != (len(ids),) or valid.shape != ids.shape:
        raise ValueError("Exposure query expects [B,M] IDs/mask and [B] timestamps")
    if np.any(ids < 0) or np.any(ids >= 2**31) or np.any(times < 0) or np.any(times >= 2**32):
        raise ValueError("Exposure query exceeds the int64 composite-key contract")
    result = np.zeros((*ids.shape, 3), dtype=np.float32)
    if not valid.any() or not len(keys):
        return result
    query_times = np.broadcast_to(times[:, None], ids.shape)[valid]
    prefixes = ids[valid] << 32
    first = np.searchsorted(keys, prefixes, side="left")
    stop = np.searchsorted(keys, prefixes + query_times, side="left")
    counts = stop - first
    seen = counts > 0
    age_hours = np.zeros(len(counts), dtype=np.float64)
    first_times = keys[first[seen]] & np.int64(0xFFFFFFFF)
    age_hours[seen] = (query_times[seen] - first_times) / 3600.0
    result[valid] = np.column_stack([np.log1p(counts), np.log1p(age_hours), seen])
    return result


class ExposureIndex:
    """One shared read-only CPU memmap for train/validation embedding stores."""

    def __init__(self, directory, cache_dirs, device="cpu"):
        directory = Path(directory)
        self.manifest_sha256 = manifest_digest(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        metadata = self.manifest
        if (
            metadata.get("schema") != "avito-exposure-index-v1"
            or metadata.get("key_dtype") != "int64"
            or metadata.get("strict_prior") is not True
            or metadata.get("timestamp_unit") != "seconds since Unix epoch"
        ):
            raise ValueError("Unsupported exposure index contract")
        caches = [json.loads((Path(path) / "manifest.json").read_text()) for path in cache_dirs]
        expected = [(cache["fingerprint"], cache["split"]) for cache in caches]
        recorded = [(cache["fingerprint"], cache["split"]) for cache in metadata["source_caches"]]
        if recorded != expected or len({item[0] for item in recorded}) != len(recorded):
            raise ValueError(
                "Exposure index source caches differ from the required training split(s)"
            )
        key_path = (directory / metadata["key_file"]).resolve()
        if key_path.parent != directory.resolve():
            raise ValueError("Exposure keys must be inside their immutable index directory")
        if (
            key_path.stat().st_size != metadata["key_file_bytes"]
            or file_digest(key_path) != metadata["sha256"]
        ):
            raise ValueError("Exposure index key file integrity mismatch")
        self.keys = np.load(key_path, mmap_mode="r", allow_pickle=False)
        if self.keys.dtype != np.dtype("int64") or self.keys.shape != (metadata["count"],):
            raise ValueError("Exposure index dtype/shape mismatch")
        previous = 0
        for start in range(0, len(self.keys), 1_000_000):
            chunk = self.keys[start : start + 1_000_000]
            if chunk[0] < previous or np.any(chunk[1:] < chunk[:-1]) or np.any((chunk >> 32) <= 0):
                raise ValueError("Exposure keys must be sorted and contain known IDs only")
            previous = int(chunk[-1])
        if manifest_digest(directory) != self.manifest_sha256:
            raise ValueError("Exposure manifest changed during loading")
        self.gpu_keys = None
        self.set_device(device)

    def set_device(self, device):
        if device not in ("cpu", "cuda"):
            raise ValueError("Exposure index device must be cpu or cuda")
        self.device = device
        if device == "cuda" and self.gpu_keys is None:
            import torch

            self.gpu_keys = torch.tensor(self.keys, dtype=torch.int64, device="cuda")
        if device == "cpu":
            self.gpu_keys = None

    def query(self, item_ids, timestamps, mask):
        if self.device == "cuda":
            return self.query_cuda(item_ids, timestamps, mask)

        def cpu_array(value):
            return value.detach().cpu().numpy() if hasattr(value, "detach") else value

        return query_keys(self.keys, cpu_array(item_ids), cpu_array(timestamps), cpu_array(mask))

    def query_cuda(self, item_ids, timestamps, mask):
        import torch

        ids = torch.as_tensor(item_ids, dtype=torch.int64, device="cuda")
        times = torch.as_tensor(timestamps, dtype=torch.int64, device="cuda")
        valid = torch.as_tensor(mask, dtype=torch.bool, device="cuda") & (ids > 0)
        if ids.ndim != 2 or times.shape != (len(ids),) or valid.shape != ids.shape:
            raise ValueError("Exposure query expects [B,M] IDs/mask and [B] timestamps")
        if ((ids < 0) | (ids >= 2**31)).any() or ((times < 0) | (times >= 2**32)).any():
            raise ValueError("Exposure query exceeds the composite-key contract")
        prefixes = ids << 32
        first = torch.searchsorted(self.gpu_keys, prefixes)
        stop = torch.searchsorted(self.gpu_keys, prefixes + times[:, None])
        counts = (stop - first).masked_fill(~valid, 0)
        seen = counts > 0
        age_hours = torch.zeros_like(counts, dtype=torch.float64)
        if seen.any():
            first_times = self.gpu_keys[first[seen]] & 0xFFFFFFFF
            age_hours[seen] = (
                times[:, None].expand_as(counts)[seen] - first_times
            ).double() / 3600.0
        return torch.stack(
            [counts.double().log1p(), age_hours.log1p(), seen.double()], dim=-1
        ).float()
