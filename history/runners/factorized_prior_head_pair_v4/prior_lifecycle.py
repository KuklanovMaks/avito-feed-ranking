"""Reviewed bounded group cleanup; direct CLI, no subreaper or model changes."""

import os
import signal
import time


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
