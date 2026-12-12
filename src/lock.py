# `--lock FILE`: wait for an exclusive flock on the file before using the machine, for
# whoever has other jobs on the same GPU.

import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from errors import LockUnavailableError, reason


if sys.platform != "win32":
    import fcntl


# How often a wait is said again.
SAY_S = 10.0


# Take the lock for the rest of the process, and return the seconds spent waiting for it.
# `on_wait` is told about a wait at once and then every `every_s`.
#
# It is never released by hand, and the descriptor stays open on purpose: the model, and the
# memory it holds on the GPU, live until the process ends, and the next job must not start
# before that.
def take(path: Path, on_wait: Callable[[float], None], every_s: float = SAY_S) -> float:
    if sys.platform == "win32":
        message = "--lock needs flock, which Windows does not have"
        raise LockUnavailableError(message)
    try:
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return _queue(descriptor, on_wait, every_s)
    except OSError as exc:
        message = f"cannot lock the lock file: {reason(exc)}"
        raise LockUnavailableError(message) from None
    return 0.0


# A blocking flock, so that this process queues with the others waiting instead of losing to
# them between two polls; a thread does the talking meanwhile.
def _queue(descriptor: int, on_wait: Callable[[float], None], every_s: float) -> float:
    since = time.monotonic()
    taken = threading.Event()

    def say() -> None:
        on_wait(0.0)
        while not taken.wait(every_s):
            on_wait(time.monotonic() - since)

    saying = threading.Thread(target=say, name="lock-wait", daemon=True)
    saying.start()
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    finally:
        taken.set()
        saying.join()
    return time.monotonic() - since
