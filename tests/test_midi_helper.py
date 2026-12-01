"""The Windows MIDI helper process survives a stuck or crashed MIDI driver.

On Windows a replug could hang or crash WinMM inside native code, which froze
or killed the backend ("failed to fetch", GPU "Not detected"). There the native
MIDI code now runs in a helper process (app/core/audio/midi_helper.py). This
checks, on Linux with virtual ALSA ports and FRAGMENTA_MIDI_HELPER=1 forcing
the Windows path:
  - the helper is used, and messages arrive as before
  - a crashed helper (SIGKILL) comes back by itself and reopens the port
  - a frozen helper (SIGSTOP, like a hung driver call) is noticed within the
    timeout, the backend keeps answering meanwhile, and the port comes back
and, without the switch, that Linux still uses the in-process code.

Run:
    venv/bin/python tests/test_midi_helper.py
"""
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

failures = 0
passed = 0


def check(name, ok):
    global failures, passed
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    if ok:
        passed += 1
    else:
        failures += 1


def default_path_unchanged():
    """Mac/Linux default: midi_input's own functions, no helper."""
    code = ("import sys; sys.path.insert(0, %r); from app.core.audio import midi_input as m; "
            "print(m.list_inputs.__module__, m.open_inputs.__module__)" % str(ROOT))
    env = {k: v for k, v in os.environ.items() if k not in ("FRAGMENTA_MIDI_HELPER", "FRAGMENTA_MIDI_INPROCESS")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.split()
    check("without the switch, Linux runs MIDI in the backend as before", out == ["app.core.audio.midi_input"] * 2)


def wait_for(fn, timeout=8.0, step=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return True
        time.sleep(step)
    return False


def helper_path():
    if not sys.platform.startswith("linux") or not os.path.exists("/dev/snd/seq"):
        print("skip helper run: needs Linux with the ALSA sequencer")
        return
    os.environ["FRAGMENTA_MIDI_HELPER"] = "1"
    from app.core.audio import midi_input as mi
    from app.core.audio import midi_helper as h
    import rtmidi

    check("the switch routes midi_input through the helper", mi.list_inputs.__module__ == "app.core.audio.midi_helper")
    out = rtmidi.MidiOut()
    out.open_virtual_port("Helper Test")
    time.sleep(0.4)
    dev = next((p for p in mi.list_inputs() if "Helper Test" in p["raw"]), None)
    check("helper lists the device", dev is not None)
    q = mi.subscribe()
    r = mi.open_inputs([dev["id"]])
    check("helper opens it", r["open"] == [dev["id"]])

    def recv(timeout=3.0):
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            return None

    out.send_message([0xB0, 1, 10])
    check("messages arrive through the helper", recv() == {"data": [0xB0, 1, 10], "port": dev["id"]})

    # Crash: the helper dies outright.
    pid1 = h.helper_pid()
    os.kill(pid1, signal.SIGKILL)
    back = wait_for(lambda: h.helper_pid() not in (None, pid1) and dev["id"] in mi.current_ports())
    check("a crashed helper restarts and reopens the port by itself", back)
    out.send_message([0xB0, 1, 20])
    check("messages flow again after the crash", recv() == {"data": [0xB0, 1, 20], "port": dev["id"]})

    # Hang: the helper stops answering (as a stuck driver call would).
    pid2 = h.helper_pid()
    os.kill(pid2, signal.SIGSTOP)
    result = {}

    def call():
        t0 = time.time()
        try:
            mi.list_inputs()
            result["outcome"] = "answered"
        except TimeoutError:
            result["outcome"] = "timeout"
        result["secs"] = time.time() - t0

    t = threading.Thread(target=call)
    t.start()
    time.sleep(0.5)
    t0 = time.time()
    _ = mi.current_ports()
    check("the backend keeps answering while the helper is stuck", time.time() - t0 < 0.1)
    t.join(15)
    check("a stuck helper is noticed within the timeout",
          result.get("outcome") == "timeout" and result.get("secs", 99) < h.LIST_TIMEOUT + 1)
    back = wait_for(lambda: h.helper_pid() not in (None, pid2) and dev["id"] in mi.current_ports())
    check("a stuck helper is replaced and the port reopens by itself", back)
    out.send_message([0xB0, 1, 30])
    check("messages flow again after the hang", recv() == {"data": [0xB0, 1, 30], "port": dev["id"]})
    try:
        os.kill(pid2, signal.SIGKILL)  # the stopped one, if still around
    except ProcessLookupError:
        pass

    mi.open_inputs([])
    check("switching the device off closes it in the helper", wait_for(lambda: mi.current_ports() == [], 3))
    mi.unsubscribe(q)
    out.delete()
    last = h.helper_pid()
    if last:
        os.kill(last, signal.SIGKILL)


if __name__ == "__main__":
    default_path_unchanged()
    helper_path()
    print(f"\n{passed}/{passed + failures} passed")
    raise SystemExit(1 if failures else 0)
