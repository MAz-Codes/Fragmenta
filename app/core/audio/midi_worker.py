"""MIDI helper process (Windows): runs the native MIDI code of midi_input.py
in a process of its own and talks to the backend over stdin/stdout, one JSON
object per line. See midi_helper.py for the backend side and why.

Requests (stdin):  {"id": n, "op": "list" | "sync" | "ping", "ports": [...]}
Replies (stdout):  {"id": n, "ok": true, "result": ...} or {"id": n, "ok": false, "error": "..."}
Events (stdout):   {"ev": "hello", "available": bool}
                   {"ev": "msg", "data": [...], "port": "..."}
                   {"ev": "open", "ports": [...]}   (whenever the open ports change)

The process ends when stdin closes, i.e. when the backend is gone.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time

# Use the native code in this process, never the helper (no recursion).
os.environ["FRAGMENTA_MIDI_INPROCESS"] = "1"
os.environ.pop("FRAGMENTA_MIDI_HELPER", None)

from app.core.audio import midi_input as native  # noqa: E402

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(name)s | %(message)s")
_out = threading.Lock()


def emit(obj) -> None:
    line = json.dumps(obj)
    with _out:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def main() -> int:
    emit({"ev": "hello", "available": native.is_available()})
    q = native.subscribe()

    def forward() -> None:
        while True:
            emit(dict({"ev": "msg"}, **q.get()))

    def report_open() -> None:
        last = None
        while True:
            cur = native.current_ports()
            if cur != last:
                last = cur
                emit({"ev": "open", "ports": cur})
            time.sleep(0.3)

    threading.Thread(target=forward, name="midi-forward", daemon=True).start()
    threading.Thread(target=report_open, name="midi-open", daemon=True).start()

    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid, op = req.get("id"), req.get("op")
        try:
            if op == "list":
                result = native.list_inputs()
            elif op == "sync":
                result = native.open_inputs(list(req.get("ports") or []))
            elif op == "ping":
                result = "pong"
            else:
                raise ValueError(f"unknown op {op!r}")
            emit({"id": rid, "ok": True, "result": result})
        except Exception as exc:  # reported back; the request fails, not the helper
            emit({"id": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
