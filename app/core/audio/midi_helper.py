"""Backend side of the MIDI helper process (Windows only).

On Windows, unplugging and replugging a controller could leave the WinMM
driver stuck or crash it inside native code, and since that code ran in the
backend, the whole backend stopped answering: every request failed ("failed to
fetch") and the GPU readout fell back to "Not detected" (user, 1 Dec). A stuck
native call can't be interrupted from Python.

So on Windows the native MIDI code runs in midi_worker.py, a process of its
own. This module offers the same functions as midi_input.py and forwards them.
If the helper stops answering or ends, it's killed and started again, and the
ports the page asked for are opened again, so the controller comes back by
itself. The backend keeps answering throughout.

Mac and Linux don't use this module (midi_input.py runs in the backend there,
as tested); FRAGMENTA_MIDI_HELPER=1 forces it, for tests only.
"""
from __future__ import annotations

import itertools
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HELLO_TIMEOUT = 15.0    # importing python-rtmidi in a fresh process
LIST_TIMEOUT = 5.0
SYNC_TIMEOUT = 12.0
RESTART_DELAY = 1.0     # between a helper ending and its restart

_lock = threading.RLock()       # helper process lifecycle + shared state
_write = threading.Lock()
_ids = itertools.count(1)
_proc: Optional[subprocess.Popen] = None
_hello = threading.Event()
_available = False
_pending: Dict[int, Dict[str, Any]] = {}
_open: List[str] = []
_wanted: List[str] = []
_subscribers: List["queue.Queue"] = []
_restarting = False


def _spawn() -> None:
    """Start the helper. Caller holds _lock."""
    global _proc, _available
    _hello.clear()
    _available = False
    env = dict(os.environ, FRAGMENTA_MIDI_INPROCESS="1", PYTHONUNBUFFERED="1")
    env.pop("FRAGMENTA_MIDI_HELPER", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_ROOT), env.get("PYTHONPATH", "")]))
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.core.audio.midi_worker"],
        cwd=str(PROJECT_ROOT), env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags,
    )
    _proc = proc
    threading.Thread(target=_read, args=(proc,), name="midi-helper-out", daemon=True).start()
    threading.Thread(target=_read_err, args=(proc,), name="midi-helper-err", daemon=True).start()
    logger.info("MIDI helper started (pid %s)", proc.pid)


def _read(proc: subprocess.Popen) -> None:
    global _available, _open
    for line in proc.stdout:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        ev = m.get("ev")
        if ev == "msg":
            payload = {"data": m.get("data"), "port": m.get("port")}
            with _lock:
                subs = list(_subscribers)
            for q in subs:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass
        elif ev == "open":
            _open = list(m.get("ports") or [])
        elif ev == "hello":
            _available = bool(m.get("available"))
            _hello.set()
        elif "id" in m:
            slot = _pending.get(m["id"])
            if slot is not None:
                slot["reply"] = m
                slot["done"].set()
    _on_exit(proc)


def _read_err(proc: subprocess.Popen) -> None:
    for line in proc.stderr:
        line = line.rstrip()
        if line:
            logger.info("MIDI helper: %s", line)


def _on_exit(proc: subprocess.Popen) -> None:
    """The helper's output ended: it crashed or was killed. Fail what's
    waiting, and bring it back if the page wants ports open."""
    global _proc, _open, _restarting
    with _lock:
        if _proc is not proc:
            return
        _proc = None
        _open = []
        for slot in list(_pending.values()):
            slot["done"].set()
        want = list(_wanted)
        if not want or _restarting:
            return
        _restarting = True
    logger.warning("MIDI helper ended (exit %s); restarting it", proc.poll())

    def again() -> None:
        global _restarting
        time.sleep(RESTART_DELAY)
        try:
            with _lock:
                _restarting = False
            _request("sync", {"ports": list(_wanted)}, SYNC_TIMEOUT)
        except Exception as exc:
            logger.warning("MIDI helper restart: %s", exc)

    threading.Thread(target=again, name="midi-helper-restart", daemon=True).start()


def _kill(reason: str) -> None:
    with _lock:
        proc = _proc
    if proc is None:
        return
    logger.warning("MIDI helper %s; killing it (pid %s)", reason, proc.pid)
    try:
        proc.kill()
    except Exception:
        pass


def _ensure() -> bool:
    """A running helper that said hello; False if MIDI is unavailable."""
    with _lock:
        if _proc is None or _proc.poll() is not None:
            _spawn()
    if not _hello.wait(HELLO_TIMEOUT):
        _kill("did not start in time")
        return False
    return _available


def _request(op: str, args: Dict[str, Any], timeout: float) -> Any:
    if not _ensure():
        raise RuntimeError("MIDI is unavailable")
    rid = next(_ids)
    slot = {"done": threading.Event(), "reply": None}
    _pending[rid] = slot
    try:
        with _lock:
            proc = _proc
        if proc is None:
            raise RuntimeError("MIDI helper not running")
        with _write:
            proc.stdin.write(json.dumps(dict(args, id=rid, op=op)) + "\n")
            proc.stdin.flush()
        if not slot["done"].wait(timeout):
            _kill(f"did not answer {op!r} within {timeout:.0f} s")
            raise TimeoutError("The MIDI system isn't answering.")
        reply = slot["reply"]
        if reply is None:
            raise TimeoutError("The MIDI helper stopped.")
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error") or "MIDI error")
        return reply.get("result")
    except TimeoutError:
        raise
    except OSError as exc:  # broken pipe: the helper is gone
        _kill(f"pipe failed ({exc})")
        raise TimeoutError("The MIDI helper stopped.") from exc
    finally:
        _pending.pop(rid, None)


# --- the midi_input API ---------------------------------------------------------------
def is_available() -> bool:
    try:
        return _ensure()
    except Exception:
        return False


def list_inputs() -> List[Dict[str, Any]]:
    """Raises TimeoutError when the helper is stuck (the route keeps the
    page's list); the helper is restarted for the next call."""
    if not is_available():
        return []
    try:
        result = _request("list", {}, LIST_TIMEOUT)
    except RuntimeError:
        return []
    return list(result or [])


def current_ports() -> List[str]:
    return sorted(_open)


def open_inputs(port_ids: List[str]) -> Dict[str, List[str]]:
    global _open
    wanted = [p for p in dict.fromkeys(port_ids) if p]
    with _lock:
        _wanted[:] = wanted
    if not is_available():
        return {"open": [], "missing": [], "failed": []}
    try:
        result = _request("sync", {"ports": wanted}, SYNC_TIMEOUT)
    except (TimeoutError, RuntimeError):
        return {"open": current_ports(), "missing": [], "failed": [p for p in wanted if p not in _open]}
    _open = list(result.get("open") or [])
    return {"open": current_ports(), "missing": list(result.get("missing") or []),
            "failed": list(result.get("failed") or [])}


def close_input() -> None:
    open_inputs([])


def subscribe() -> "queue.Queue":
    q: "queue.Queue" = queue.Queue(maxsize=512)
    with _lock:
        _subscribers.append(q)
    return q


def unsubscribe(q: "queue.Queue") -> None:
    with _lock:
        if q in _subscribers:
            _subscribers.remove(q)


def helper_pid() -> Optional[int]:
    """For tests."""
    with _lock:
        return _proc.pid if _proc is not None else None
