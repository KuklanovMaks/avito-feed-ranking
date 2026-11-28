"""Shared leases and bounded owned-child cleanup; no model or feature changes."""

import os
import signal
import subprocess
import time
from pathlib import Path


def lock_paths(args):
    root = Path(args.run)
    return (
        root.parent / f".{root.name}.lock",
        Path(args.campaign_run) / ".mature_two_epochs.lock",
        Path(args.campaign_run) / ".night_screen.lock",
        Path(args.reference_run) / ".matched_extension.lock",
    )


def inherited_leases(args):
    import fcntl

    descriptors = tuple(map(int, args.lease_fds.split(",")))
    if len(descriptors) != 4 or len(set(descriptors)) != 4:
        raise ValueError("Worker requires all four inherited controller leases.")
    for descriptor, path in zip(descriptors, lock_paths(args)):
        actual, expected = os.fstat(descriptor), path.stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("Inherited lease points to a different lock file.")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return descriptors


def owned_process(command, log, timeout, lease_fds):
    """Allow group-boundary checkpointing; kill only this new owned group if stuck."""
    with log.open("x", encoding="utf-8") as stream:
        child = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=lease_fds,
        )
        try:
            try:
                code = child.wait(timeout=timeout)
            except BaseException:
                if child.poll() is None:
                    os.kill(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        signal_group(child.pid, signal.SIGKILL)
                        child.wait(timeout=15)
                raise
            if code:
                raise RuntimeError(f"Owned rank-pair process exited {code}; see {log}.")
        finally:
            # A dead worker can leave DataLoader descendants. Keep the shared
            # leases until its owned group is gone on success and every failure.
            cleanup_group(child.pid)


def signal_group(group, sig):
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        return False
    return True


def wait_group(group, seconds):
    deadline = time.monotonic() + seconds
    while signal_group(group, 0):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def cleanup_group(group):
    if not signal_group(group, signal.SIGTERM):
        return
    if not wait_group(group, 15):
        signal_group(group, signal.SIGKILL)
        if not wait_group(group, 15):
            raise RuntimeError(
                "Owned process group survived bounded cleanup; inspect it before another GPU job."
            )
