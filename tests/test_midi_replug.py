"""MIDI devices keep their id across unplug / replug.

Windows (WinMM) appends the port's index to its name and Linux (ALSA) its
client:port, and both can change on a replug, so a replugged controller
showed up as a second device and its mappings went dead. The backend now
knows a port by its name without that number, closes the handle of a device
that was unplugged, and opens it afresh when it's back.

The naming checks are pure. The replug run uses virtual ALSA ports on Linux
(skipped elsewhere or without /dev/snd/seq). Run:
    venv/bin/python tests/test_midi_replug.py
"""
import os
import queue
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.audio import midi_input as mi  # noqa: E402

failures = 0
passed = 0


def check(name, ok):
    global failures, passed
    print(("PASS " if ok else "FAIL ") + name)
    if ok:
        passed += 1
    else:
        failures += 1


def naming():
    check("windows: index left out", mi.stable_id("Midi Fighter Twister 0", "win32") == "Midi Fighter Twister")
    check("windows: replugged index gives the same id",
          mi.stable_id("Midi Fighter Twister 3", "win32") == mi.stable_id("Midi Fighter Twister 0", "win32"))
    check("windows: a number in the device's own name stays",
          mi.stable_id("X-TOUCH MINI 1 2", "win32") == "X-TOUCH MINI 1")
    check("linux: client:port left out",
          mi.stable_id("Midi Fighter Twister:Midi Fighter Twister MIDI 1 24:0", "linux")
          == "Midi Fighter Twister:Midi Fighter Twister MIDI 1")
    check("mac: name unchanged", mi.stable_id("Midi Fighter Twister", "darwin") == "Midi Fighter Twister")

    t = mi._port_table(["Twister 0", "Twister 1", "X-TOUCH MINI 2"], "win32")
    check("two identical devices: second gets (2)", [p["id"] for p in t] == ["Twister", "Twister (2)", "X-TOUCH MINI"])
    check("table keeps the system's index and name", [(p["index"], p["raw"]) for p in t][1] == (1, "Twister 1"))

    renamed = mi.migrate_ids(["Midi Fighter Twister 0", "X-TOUCH MINI 1"], "win32")
    check("old windows ids move over", renamed == {"Midi Fighter Twister 0": "Midi Fighter Twister",
                                                   "X-TOUCH MINI 1": "X-TOUCH MINI"})
    check("mac ids aren't touched", mi.migrate_ids(["Twister"], "darwin") == {})


def _wait_ports(name, present, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        ids = [p["id"] for p in mi.list_inputs()]
        if (name in ids) == present:
            return True
        time.sleep(0.05)
    return False


def _recv(q, timeout=2.0):
    try:
        return q.get(timeout=timeout)
    except queue.Empty:
        return None


def replug():
    if not sys.platform.startswith("linux") or not os.path.exists("/dev/snd/seq") or not mi.is_available():
        print("skip replug run: needs Linux with ALSA sequencer and python-rtmidi")
        return
    import rtmidi
    q = mi.subscribe()
    try:
        out = rtmidi.MidiOut()
        out.open_virtual_port("Fragmenta Replug Test")
        _wait_ports("RtMidiOut Client:Fragmenta Replug Test", True)
        dev = next(p for p in mi.list_inputs() if "Fragmenta Replug Test" in p["raw"])
        check("virtual device listed by id without client:port", dev["id"] == "RtMidiOut Client:Fragmenta Replug Test")
        first_raw = dev["raw"]

        r = mi.open_inputs([dev["id"]])
        check("opens by id", r["open"] == [dev["id"]])
        out.send_message([0xB0, 7, 64])
        msg = _recv(q)
        check("message arrives tagged with the id", msg == {"data": [0xB0, 7, 64], "port": dev["id"]})

        # Unplug: the page asks again because the device left the list.
        out.delete()  # removes the virtual port, like pulling the cable
        check("unplugged device leaves the list", _wait_ports(dev["id"], False))
        r = mi.open_inputs([dev["id"]])
        check("unplugged device reported missing", r["missing"] == [dev["id"]])
        check("its dead handle is closed", dev["id"] not in mi.current_ports())

        # Some other ALSA client takes a client number, so the replugged one
        # comes back under a different system name, as hardware does.
        spacer = rtmidi.MidiOut()
        spacer.open_virtual_port("spacer")
        out = rtmidi.MidiOut()
        out.open_virtual_port("Fragmenta Replug Test")
        check("replugged device back under the same id", _wait_ports(dev["id"], True))
        again = next(p for p in mi.list_inputs() if p["id"] == dev["id"])
        check("system name changed on the replug (as on hardware)", again["raw"] != first_raw)
        check("no second copy of the device", sum(1 for p in mi.list_inputs() if "Fragmenta Replug Test" in p["raw"]) == 1)
        r = mi.open_inputs([dev["id"]])
        check("reopens after the replug", r["open"] == [dev["id"]])
        out.send_message([0xB0, 7, 99])
        msg = _recv(q)
        check("messages flow again with the same id", msg == {"data": [0xB0, 7, 99], "port": dev["id"]})

        # Fast replug between two polls: open, but the system name moved on.
        out.delete()  # removes the virtual port, like pulling the cable
        spacer2 = rtmidi.MidiOut()
        spacer2.open_virtual_port("spacer2")
        out = rtmidi.MidiOut()
        out.open_virtual_port("Fragmenta Replug Test")
        _wait_ports(dev["id"], True)
        r = mi.open_inputs([dev["id"]])
        out.send_message([0xB0, 7, 12])
        msg = _recv(q)
        check("a fast replug between polls also reconnects", msg == {"data": [0xB0, 7, 12], "port": dev["id"]})

        # Replug with the page doing nothing (no open_inputs call), as when
        # Settings > MIDI is closed. Linux often hands the device its old
        # system name back; the backend's watcher must reconnect on its own.
        raw_before = next(p for p in mi.list_inputs() if p["id"] == dev["id"])["raw"]
        out.delete()
        time.sleep(mi.WATCH_INTERVAL * 2.5)
        check("watcher closes the unplugged device by itself", dev["id"] not in mi.current_ports())
        out = rtmidi.MidiOut()
        out.open_virtual_port("Fragmenta Replug Test")
        time.sleep(mi.WATCH_INTERVAL * 2.5)
        raw_after = next(p for p in mi.list_inputs() if p["id"] == dev["id"])["raw"]
        print(f"     (system name {raw_before!r} -> {raw_after!r})")
        check("watcher reopens it by itself", dev["id"] in mi.current_ports())
        out.send_message([0xB0, 7, 55])
        msg = _recv(q)
        check("messages flow after a replug nobody told the backend about", msg == {"data": [0xB0, 7, 55], "port": dev["id"]})

        mi.open_inputs([])
        check("a device the page stops wanting stays closed", mi.current_ports() == [])
        mi.close_input()
        check("close_input closes everything", mi.current_ports() == [])
        for o in (out, spacer, spacer2):
            o.delete()
    finally:
        mi.unsubscribe(q)


if __name__ == "__main__":
    naming()
    replug()
    print(f"\n{passed}/{passed + failures} passed")
    raise SystemExit(1 if failures else 0)
