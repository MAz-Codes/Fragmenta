"""End the backend when the launcher that started it is gone.

start.py stops the backend it started when its window closes, but only when
start.py itself gets to run its cleanup. Quitting with Cmd+Q on a Mac ends the
process from inside AppKit, so that cleanup never runs and the backend kept
going. On an installed Mac build that also kept the app "running" with no
window, so it couldn't be opened again: the backend held the output pipe the
app's launcher reads until it closes.

start.py passes its own process id in FRAGMENTA_PARENT_PID. A daemon thread
checks once a second that the process is still there (compared by start time,
so a reused id doesn't count) and ends the backend the same way start.py's
terminate() would.
"""
from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

ENV_VAR = "FRAGMENTA_PARENT_PID"


def _parent_alive(pid: int, started: float) -> bool:
    import psutil
    try:
        return psutil.Process(pid).create_time() == started
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except psutil.Error:
        return True  # can't tell (permissions): leave the backend running


def start(interval: float = 1.0) -> bool:
    """Start watching the parent named in FRAGMENTA_PARENT_PID. Returns False
    when there's nothing to watch."""
    raw = os.environ.get(ENV_VAR, "")
    try:
        pid = int(raw)
    except ValueError:
        return False
    try:
        import psutil
        started = psutil.Process(pid).create_time()
    except Exception:
        return False

    def watch() -> None:
        while _parent_alive(pid, started):
            time.sleep(interval)
        logger.info("The launcher (pid %s) has quit; stopping the backend.", pid)
        logging.shutdown()
        os._exit(0)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()
    return True
