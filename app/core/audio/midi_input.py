"""Native MIDI input.

Reads hardware MIDI via python-rtmidi (CoreMIDI on macOS, WinMM on Windows,
ALSA on Linux) so MIDI works regardless of the web engine the OS gives us —
WKWebView has no Web MIDI, WebView2's is flaky. Same pattern as the native
Ableton Link binding in link_sync.py: wrap an optional native lib and no-op
gracefully if it isn't importable.

The backend owns the *transport* only: it enumerates input ports, opens one,
and broadcasts incoming messages to subscribers (drained by the SSE endpoint
in app.py). All mapping / learn / takeover logic stays in the frontend
MidiContext — it just consumes these events instead of Web MIDI.
"""
from __future__ import annotations

import ctypes
import glob
import logging
import os
import queue
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional


def _preload_bundled_jack() -> None:
    """Work around a broken RPATH in python-rtmidi's manylinux wheel.

    The wheel bundles libjack as `python_rtmidi/libjack-<hash>.so.*`, but the
    `_rtmidi` extension's RPATH points at a directory that doesn't exist
    (`$ORIGIN/../python_rtmidi.` — note the stray trailing dot), so the loader
    can't find it and `import rtmidi` dies with
    `ImportError: libjack-<hash>.so...: cannot open shared object file`.

    The bundled lib's soname matches the extension's DT_NEEDED exactly, so
    dlopen'ing it with RTLD_GLOBAL first lets the loader satisfy the dependency
    from the already-loaded object. Doing it here (rather than patching the
    venv) survives a pip reinstall and needs no patchelf/root. Linux-only; a
    no-op everywhere the glob finds nothing.
    """
    if not sys.platform.startswith("linux"):
        return
    for base in sys.path:
        if not base or not os.path.isdir(base):
            continue
        for lib in glob.glob(os.path.join(base, "python_rtmidi*", "libjack-*.so*")):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


try:
    import rtmidi  # python-rtmidi
    _RTMIDI_OK = True
except Exception:  # pragma: no cover - import guard
    # Most likely the bundled-libjack RPATH bug — preload it and retry once.
    try:
        _preload_bundled_jack()
        import rtmidi
        _RTMIDI_OK = True
    except Exception:
        rtmidi = None
        _RTMIDI_OK = False

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_inputs: Dict[str, Any] = {}         # open ports: id -> rtmidi.MidiIn
_raw_names: Dict[str, str] = {}      # open ports: id -> the system's name when opened
_subscribers: List["queue.Queue"] = []


_coremidi_lock = threading.Lock()
_coremidi_started = False


def _ensure_coremidi_runloop() -> None:
    """Let a long-running process see MIDI devices plugged in after it started.

    CoreMIDI updates its device list on the run loop of the thread that created
    the process's first client, and our Flask threads don't run one, so a new
    device stayed invisible until the app restarted. Keep one thread, with a
    client and a run loop, for the life of the process. macOS only.
    """
    global _coremidi_started
    if sys.platform != "darwin" or not _RTMIDI_OK:
        return
    with _coremidi_lock:
        if _coremidi_started:
            return
        _coremidi_started = True
    ready = threading.Event()

    def pump() -> None:
        try:
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cf.CFRunLoopRunInMode.restype = ctypes.c_int32
            cf.CFRunLoopRunInMode.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]
            mode = ctypes.c_void_p.in_dll(cf, "kCFRunLoopDefaultMode")
            client = rtmidi.MidiIn()  # noqa: F841 - kept alive with the thread
        finally:
            ready.set()
        run_finished = 1  # kCFRunLoopRunFinished: no sources yet, so it returns at once
        while True:
            if cf.CFRunLoopRunInMode(mode, 1.0, False) == run_finished:
                time.sleep(0.25)

    threading.Thread(target=pump, name="coremidi-runloop", daemon=True).start()
    ready.wait(timeout=2)


def is_available() -> bool:
    """True if the native MIDI backend is importable."""
    return _RTMIDI_OK


# The system's port names carry a number that can change when a device is
# unplugged and plugged back in: WinMM appends the port's index
# ("Midi Fighter Twister 0" -> "... 1") and ALSA its client:port
# ("...:Midi Fighter Twister MIDI 1 24:0" -> "... 28:0"). The id leaves that
# number out, so a replugged device is the same device, and its saved
# selection, channel filter and mappings still apply. Two identical devices
# get " (2)", " (3)" in the order the system lists them.
_SUFFIX = {"win32": re.compile(r"\s\d+$"), "linux": re.compile(r"\s\d+:\d+$")}


def stable_id(raw: str, platform: Optional[str] = None) -> str:
    """The system's port name without its changing number."""
    plat = platform or ("linux" if sys.platform.startswith("linux") else sys.platform)
    rule = _SUFFIX.get(plat)
    return rule.sub("", raw) if rule else raw


def _port_table(raw_names: List[str], platform: Optional[str] = None) -> List[Dict[str, Any]]:
    seen: Dict[str, int] = {}
    table = []
    for index, raw in enumerate(raw_names):
        base = stable_id(raw, platform)
        seen[base] = seen.get(base, 0) + 1
        pid = base if seen[base] == 1 else f"{base} ({seen[base]})"
        table.append({"id": pid, "name": pid, "index": index, "raw": raw})
    return table


def _present_ports() -> List[Dict[str, Any]]:
    probe = rtmidi.MidiIn()
    try:
        return _port_table(probe.get_ports())
    finally:
        probe.delete()


def list_inputs() -> List[Dict[str, Any]]:
    """Enumerate input ports. `id` is the port's name without the number the
    system may change on a replug; `index` is its current rtmidi index."""
    if not _RTMIDI_OK:
        return []
    _ensure_coremidi_runloop()
    if not _rtmidi_guard.acquire(timeout=_GUARD_TIMEOUT):
        raise TimeoutError("The MIDI system isn't answering.")
    try:
        return _present_ports()
    finally:
        _rtmidi_guard.release()


def current_ports() -> List[str]:
    with _lock:
        return sorted(_inputs)


def _on_message(event, port=None) -> None:
    """rtmidi callback (runs on its own thread). `event` is (message, delta),
    `port` the name of the port it came in on. Broadcast the raw status/data
    bytes so the frontend can reuse its Web-MIDI-shaped dispatcher, plus the
    port, so mappings can tell two controllers apart."""
    message, _delta = event
    payload = {"data": list(message), "port": port}
    with _lock:
        subs = list(_subscribers)
    for q in subs:
        try:
            q.put_nowait(payload)
        except queue.Full:
            pass  # slow consumer — drop rather than block the MIDI thread


# Serializes every call into the MIDI system (enumerate, open, close).
# Distinct from `_lock`, which only guards quick state reads/writes and is
# taken inside the close path. Without it, two concurrent /api/midi/select
# calls interleave and the losing MidiIn leaks open with a live callback, and
# on Windows the device list polled from Settings ran into an open or close
# in progress. Waiting for it times out, so a MIDI driver that stops answering
# fails that one request instead of tying up the backend.
_rtmidi_guard = threading.Lock()
_GUARD_TIMEOUT = 10.0


def _close_locked(name: str) -> None:
    """Close one port. Caller must hold _rtmidi_guard."""
    with _lock:
        mi = _inputs.pop(name, None)
        _raw_names.pop(name, None)
    if mi is None:
        return
    for step in (mi.cancel_callback, mi.close_port, mi.delete):
        try:
            step()
        except Exception:
            pass


def close_input() -> None:
    """Close every open port."""
    if not _rtmidi_guard.acquire(timeout=_GUARD_TIMEOUT):
        return
    try:
        for name in current_ports():
            _close_locked(name)
    finally:
        _rtmidi_guard.release()


def migrate_ids(saved: List[str], platform: Optional[str] = None) -> Dict[str, str]:
    """Ids saved before the number was left out -> today's ids. Only for a
    one-time move of an old selection; today's ids may themselves end in a
    number that belongs to the device's name."""
    return {old: stable_id(old, platform) for old in saved if stable_id(old, platform) != old}


# The ports the page last asked for. The watcher below keeps them connected
# across unplug / replug on its own, whatever the page is doing.
_wanted: List[str] = []
_watcher_started = False
WATCH_INTERVAL = 1.0


def _sync_locked(wanted: List[str], result: Optional[Dict[str, List[str]]] = None) -> None:
    """Make the open ports match `wanted` and what is plugged in. A port that
    was unplugged is closed, so plugging it back in opens it afresh. Caller
    must hold _rtmidi_guard."""
    present = {p["id"]: p for p in _present_ports()}
    for name in current_ports():
        port = present.get(name)
        # Gone, or back under a new system name: its handle is dead.
        if name not in wanted or port is None or port["raw"] != _raw_names.get(name):
            _close_locked(name)

    for name in wanted:
        if name in current_ports():
            continue
        port = present.get(name)
        if port is None:
            if result is not None:
                result["missing"].append(name)
            continue
        mi = rtmidi.MidiIn()
        try:
            mi.open_port(port["index"])
        except Exception:
            mi.delete()
            if result is not None:
                result["failed"].append(name)
            continue
        # Drop sysex / timing-clock / active-sensing so the stream stays to
        # the control messages the mapper cares about (CC + notes).
        mi.ignore_types(sysex=True, timing=True, active_sense=True)
        mi.set_callback(_on_message, name)
        with _lock:
            _inputs[name] = mi
            _raw_names[name] = port["raw"]
        if result is None:
            logger.info("MIDI input reconnected: %s", name)


def _watch() -> None:
    """Once a second, while any port is wanted: close the ones that were
    unplugged and reopen the ones that came back. Linux can give a replugged
    device its old name back, so without this the backend kept listening on
    the dead handle unless the page happened to notice the gap. Skips a round
    when the MIDI system is busy."""
    while True:
        time.sleep(WATCH_INTERVAL)
        with _lock:
            wanted = list(_wanted)
        if not wanted and not current_ports():
            continue
        if not _rtmidi_guard.acquire(timeout=0.5):
            continue
        try:
            _sync_locked(wanted)
        except Exception as exc:  # never let the watcher die
            logger.warning("MIDI watcher round failed: %s", exc)
        finally:
            _rtmidi_guard.release()


def _ensure_watcher() -> None:
    global _watcher_started
    with _lock:
        if _watcher_started:
            return
        _watcher_started = True
    threading.Thread(target=_watch, name="midi-watch", daemon=True).start()


def open_inputs(port_ids: List[str]) -> Dict[str, List[str]]:
    """Listen to exactly these ports (by id): close the others, open the new
    ones, and keep them connected across unplug / replug from then on.
    Returns the ports now open, the ones not plugged in, and the ones that
    are plugged in but wouldn't open (on Windows, another app holding the
    port)."""
    result: Dict[str, List[str]] = {"open": [], "missing": [], "failed": []}
    if not _RTMIDI_OK:
        return result
    _ensure_coremidi_runloop()
    wanted = [p for p in dict.fromkeys(port_ids) if p]
    with _lock:
        _wanted[:] = wanted
    if not _rtmidi_guard.acquire(timeout=_GUARD_TIMEOUT):
        result["failed"] = wanted
        return result
    try:
        _sync_locked(wanted, result)
    finally:
        _rtmidi_guard.release()
    _ensure_watcher()
    result["open"] = current_ports()
    return result


def subscribe() -> "queue.Queue":
    q: "queue.Queue" = queue.Queue(maxsize=512)
    with _lock:
        _subscribers.append(q)
    return q


def unsubscribe(q: "queue.Queue") -> None:
    with _lock:
        if q in _subscribers:
            _subscribers.remove(q)


# Windows: the native code above runs in a helper process instead (see
# midi_helper.py: a WinMM hang or crash on a replug took the backend down).
# Mac and Linux keep using it here, unchanged. FRAGMENTA_MIDI_HELPER=1 forces
# the helper elsewhere (tests); the helper itself sets FRAGMENTA_MIDI_INPROCESS.
if os.environ.get("FRAGMENTA_MIDI_INPROCESS") != "1" and (
        sys.platform == "win32" or os.environ.get("FRAGMENTA_MIDI_HELPER") == "1"):
    from app.core.audio.midi_helper import (  # noqa: E402,F401
        is_available, list_inputs, current_ports, open_inputs, close_input, subscribe, unsubscribe,
    )
