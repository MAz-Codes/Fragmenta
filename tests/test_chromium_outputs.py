"""Chromium app mode (Linux) lists every audio output.

Chromium shows output devices only to pages with microphone permission, so
the app's fresh profile listed the system device alone. start.py writes that
permission for the app's page into the profile before launching. Checked by
hand on 1 Dec 2026: a fresh profile saw 1 unnamed output, one with the
permission written saw Default + the 3 outputs PipeWire has.

Run:
    venv/bin/python tests/test_chromium_outputs.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import start  # noqa: E402

ORIGIN = "http://127.0.0.1:5001"
failures = 0


def check(name, ok):
    global failures
    print(("PASS " if ok else "FAIL ") + name)
    failures += 0 if ok else 1


def mic(profile):
    prefs = json.loads((profile / "Default" / "Preferences").read_text())
    return prefs["profile"]["content_settings"]["exceptions"]["media_stream_mic"]


with tempfile.TemporaryDirectory() as d:
    fresh = Path(d) / "fresh"
    start._chromium_show_output_devices(fresh, ORIGIN)
    check("fresh profile gets the permission", mic(fresh) == {f"{ORIGIN},*": {"setting": 1}})

    used = Path(d) / "used"
    (used / "Default").mkdir(parents=True)
    (used / "Default" / "Preferences").write_text(json.dumps({
        "browser": {"window_placement": {"left": 10}},
        "profile": {"content_settings": {"exceptions": {
            "media_stream_mic": {f"{ORIGIN},*": {"last_used": "1343"}},
            "cookies": {"x": 1}}}}}))
    start._chromium_show_output_devices(used, ORIGIN)
    prefs = json.loads((used / "Default" / "Preferences").read_text())
    check("existing entry gains the setting, keeps its keys",
          mic(used)[f"{ORIGIN},*"] == {"last_used": "1343", "setting": 1})
    check("the rest of the profile is untouched",
          prefs["browser"] == {"window_placement": {"left": 10}}
          and prefs["profile"]["content_settings"]["exceptions"]["cookies"] == {"x": 1})

    before = (used / "Default" / "Preferences").stat().st_mtime_ns
    start._chromium_show_output_devices(used, ORIGIN)
    check("already granted: file not rewritten", (used / "Default" / "Preferences").stat().st_mtime_ns == before)

    start._chromium_show_output_devices(used, "http://127.0.0.1:5002")
    check("another port gets its own entry", set(mic(used)) == {f"{ORIGIN},*", "http://127.0.0.1:5002,*"})

    broken = Path(d) / "broken"
    (broken / "Default").mkdir(parents=True)
    (broken / "Default" / "Preferences").write_text("{not json")
    start._chromium_show_output_devices(broken, ORIGIN)
    check("unreadable Preferences left alone", (broken / "Default" / "Preferences").read_text() == "{not json")

print("\nall passed" if not failures else f"\n{failures} failed")
raise SystemExit(1 if failures else 0)
