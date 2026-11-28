"""Local Colab staging of an existing archive; no downloads or data deletion."""

import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import psutil
import torch
from tqdm.auto import tqdm


def stage_data(archive, destination, reserve_gib=30):
    """Extract safely, verifying ZIP CRCs; reuse only a completed staging marker.

    Interrupted runs re-extract archive members. Existing non-staged files are
    never overwritten. Keep the archive unchanged throughout extraction.
    """
    archive = Path(archive).resolve()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".avito-stage-complete.json"
    pending = destination / ".avito-stage-pending.json"
    stat = archive.stat()
    identity = {"archive": str(archive), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    with zipfile.ZipFile(archive) as source:
        members = []
        seen = set()
        for info in source.infolist():
            name = PurePosixPath(info.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in info.filename
                or ":" in info.filename
                or ((info.external_attr >> 16) & 0o170000) == 0o120000
            ):
                raise ValueError(f"Unsafe archive member: {info.filename}")
            target = destination.joinpath(*name.parts).resolve()
            if not target.is_relative_to(destination) or target == destination:
                raise ValueError(f"Unsafe archive target: {info.filename}")
            if target in (marker, pending) or target in seen:
                raise ValueError(f"Reserved or duplicate archive target: {info.filename}")
            seen.add(target)
            if not info.is_dir():
                members.append((info, target))

        manifest = {
            **identity,
            "files": [
                {"name": info.filename, "bytes": info.file_size, "crc": info.CRC}
                for info, _ in members
            ],
        }
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved != manifest:
                raise ValueError("Staging marker differs; choose a new destination.")
            if all(
                path.is_file() and path.stat().st_size == info.file_size for info, path in members
            ):
                return destination
            raise ValueError("Completed staging has missing/changed files; use a new destination.")

        restarting = pending.exists()
        if restarting and json.loads(pending.read_text(encoding="utf-8")) != manifest:
            raise ValueError(
                "Incomplete staging belongs to another archive; use a new destination."
            )
        if not restarting and any(path.exists() for _, path in members):
            raise FileExistsError(
                "Destination contains unstaged archive paths; use a new destination."
            )
        total = sum(info.file_size for info, _ in members)
        # Conservatively allow a complete extra extraction plus cache headroom.
        required = total + int(reserve_gib * 1024**3)
        if reserve_gib < 0 or shutil.disk_usage(destination).free < required:
            raise OSError(f"Staging requires {required / 1024**3:.1f} GiB free including reserve.")
        if not restarting:
            with pending.open("x", encoding="utf-8") as output:
                json.dump(manifest, output)

        with tqdm(total=total, desc="Extract competition", unit="B", unit_scale=True) as progress:
            for info, target in members:
                target.parent.mkdir(parents=True, exist_ok=True)
                # A unique sibling temporary file cannot replace another user's partial file.
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, prefix=".avito-extract-", delete=False
                ) as output:
                    temporary = Path(output.name)
                    with source.open(info) as compressed:
                        while chunk := compressed.read(8 * 1024**2):
                            output.write(chunk)
                            progress.update(len(chunk))
                # Reading the complete ZipExtFile above verifies its CRC before replacement.
                os.replace(temporary, target)
        after = archive.stat()
        if after.st_size != stat.st_size or after.st_mtime_ns != stat.st_mtime_ns:
            raise OSError("Archive changed during extraction; completion was not recorded.")
        os.replace(pending, marker)
    return destination


def runtime_summary(disk_path="/content"):
    """Report the assigned hardware; this does not estimate training throughput."""
    cuda = torch.cuda.is_available()
    device = torch.cuda.get_device_properties(torch.cuda.current_device()) if cuda else None
    memory = psutil.virtual_memory()
    return {
        "torch": str(torch.__version__),
        "cuda_device": device.name if device else None,
        "vram_gib": round(device.total_memory / 1024**3, 2) if device else None,
        "cpu_count": psutil.cpu_count(),
        "ram_total_gib": round(memory.total / 1024**3, 2),
        "ram_available_gib": round(memory.available / 1024**3, 2),
        "disk_free_gib": round(shutil.disk_usage(disk_path).free / 1024**3, 2),
    }
