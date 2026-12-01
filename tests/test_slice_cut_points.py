"""Slicing at cut points placed by hand, and the suggested cuts.

The Slice dialog sends exact cut times; "Place cuts for me" asks where the
evenly spaced cuts would land. Pure checks of the plan, then both routes on a
throwaway project. The source file a linked clip points at is never touched.

Run:
    venv/bin/python tests/test_slice_cut_points.py
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

failures = 0
passed = 0


def check(name, ok):
    global failures, passed
    print(("PASS " if ok else "FAIL ") + name)
    if ok:
        passed += 1
    else:
        failures += 1


def plans():
    from app.backend.data.slicing import plans_from_cuts
    p = plans_from_cuts(40.0, [12.5, 3.25, 30.0, 3.25])
    check("pieces run cut to cut, sorted, duplicates gone",
          [(x.start_sec, x.end_sec) for x in p] == [(0.0, 3.25), (3.25, 12.5), (12.5, 30.0), (30.0, 40.0)])
    p = plans_from_cuts(40.0, [10.0, 20.0], overlap_sec=0.5)
    check("overlap: every piece after the first starts earlier",
          [(x.start_sec, x.end_sec) for x in p] == [(0.0, 10.0), (9.5, 20.0), (19.5, 40.0)])
    p = plans_from_cuts(40.0, [-1, 0.01, 20.0, 39.99, 55])
    check("cuts outside or at the edges are dropped", [x.end_sec for x in p] == [20.0, 40.0])
    for bad, why in (([], "no cuts"), ([-3, 99], "only outside cuts")):
        try:
            plans_from_cuts(40.0, bad)
            check(f"refused: {why}", False)
        except ValueError:
            check(f"refused: {why}", True)
    try:
        plans_from_cuts(40.0, [5.0, 6.0], overlap_sec=1.0)
        check("refused: overlap as long as the shortest piece", False)
    except ValueError:
        check("refused: overlap as long as the shortest piece", True)


def routes():
    import numpy as np
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = d / "src"
        src.mkdir()
        sr = 22050
        x = 0.1 * np.sin(2 * np.pi * 220 * np.arange(sr * 30) / sr)
        x[int(14 * sr):int(16 * sr)] = 0.0  # a quiet spot at 14-16 s
        sf.write(src / "long.wav", x.astype("float32"), sr)
        before = (src / "long.wav").read_bytes()
        os.environ["FRAGMENTA_PROJECTS_DIR"] = str(d / "projects")
        from app.backend.app import app
        c = app.test_client()
        c.post("/api/projects", json={"name": "p"})
        r = c.post("/api/projects/p/ingest", json={"folder_path": str(src), "mode": "symlink"})
        check("test clip linked into a project", r.status_code == 200)
        base = "/api/projects/p/clip/long.wav"

        r = c.post(base + "/slice/suggest", json={"target_duration": 10, "strategy": "hard"})
        check("suggest, exactly: every 10 s", r.get_json() == {"cuts": [10.0, 20.0], "duration": 30.0})
        r = c.post(base + "/slice/suggest", json={"target_duration": 15, "strategy": "silence"})
        cut = (r.get_json() or {}).get("cuts", [None])[0]
        check("suggest, quiet spot: lands in the silence", cut is not None and 14.0 <= cut <= 16.0)
        check("suggest refuses a bad target", c.post(base + "/slice/suggest", json={"target_duration": 0}).status_code == 400)
        check("slice refuses non-numbers", c.post(base + "/slice", json={"cut_points": [1, True]}).status_code == 400)
        check("slice refuses an empty list", c.post(base + "/slice", json={"cut_points": []}).status_code == 400)

        r = c.post(base + "/slice", json={"cut_points": [7.5, 21.0], "overlap_sec": 0.25})
        kids = (r.get_json() or {}).get("children", [])
        check("slice at the cuts: 3 pieces", r.status_code == 200 and len(kids) == 3)
        lens = [round(sf.info(d / "projects" / "p" / k["file_name"]).duration, 2) for k in kids]
        check("piece lengths follow the cuts and overlap", lens == [7.5, 13.75, 9.25])
        check("the linked source file is untouched", (src / "long.wav").read_bytes() == before)
        r = c.post(base + "/slice", json={"target_duration": 10, "overlap_sec": 0, "strategy": "hard"})
        check("the parent is gone from the project", r.status_code == 404)


if __name__ == "__main__":
    plans()
    routes()
    print(f"\n{passed}/{passed + failures} passed")
    raise SystemExit(1 if failures else 0)
