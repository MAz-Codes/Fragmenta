"""The backend ends itself when the launcher that started it is gone.

Quitting with Cmd+Q on a Mac ends start.py without its cleanup, which left the
backend running. Here a stand-in launcher starts a stand-in backend that runs
app/core/parent_watch.py, then the launcher is killed outright (no cleanup,
like Cmd+Q). The backend must exit within a few seconds.

Pure stdlib + the project venv; no pytest required. Run:
    venv/bin/python tests/test_parent_watch.py
"""
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core import parent_watch  # noqa: E402

BACKEND = textwrap.dedent("""\
    import sys, time
    sys.path.insert(0, sys.argv[1])
    from app.core import parent_watch
    print("watching" if parent_watch.start(interval=0.2) else "not watching", flush=True)
    time.sleep(60)
""")

LAUNCHER = textwrap.dedent("""\
    import os, subprocess, sys, time
    env = dict(os.environ)
    if sys.argv[3] == "pass":
        env["FRAGMENTA_PARENT_PID"] = str(os.getpid())
    else:
        env.pop("FRAGMENTA_PARENT_PID", None)
    child = subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]], env=env,
                             stdout=open(sys.argv[4], "w"))
    print(child.pid, flush=True)
    time.sleep(60)
""")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie (exited, not yet reaped by init) counts as gone.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def _run(mode: str, tmp: Path) -> tuple[str, bool]:
    backend = tmp / "backend.py"
    launcher = tmp / "launcher.py"
    out = tmp / f"backend-{mode}.out"
    backend.write_text(BACKEND)
    launcher.write_text(LAUNCHER)
    proc = subprocess.Popen([sys.executable, str(launcher), str(backend), str(ROOT), mode, str(out)],
                            stdout=subprocess.PIPE, text=True)
    child = int(proc.stdout.readline())
    deadline = time.time() + 20
    while time.time() < deadline and not out.read_text().strip():
        time.sleep(0.1)
    said = out.read_text().strip()
    proc.send_signal(signal.SIGKILL)  # no cleanup, like Cmd+Q
    proc.wait()
    deadline = time.time() + 5
    while time.time() < deadline and _alive(child):
        time.sleep(0.1)
    gone = not _alive(child)
    if not gone:
        os.kill(child, signal.SIGKILL)
    return said, gone


def main() -> int:
    failures = 0

    def check(name, ok):
        nonlocal failures
        print(("PASS " if ok else "FAIL ") + name)
        failures += 0 if ok else 1

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        said, gone = _run("pass", tmp)
        check("backend watches the launcher it was given", said == "watching")
        check("backend exits once the launcher is killed", gone)
        said, gone = _run("none", tmp)
        check("without FRAGMENTA_PARENT_PID nothing is watched", said == "not watching")
        check("without FRAGMENTA_PARENT_PID the backend keeps running", not gone)

    os.environ[parent_watch.ENV_VAR] = "not-a-pid"
    check("a bad FRAGMENTA_PARENT_PID is ignored", parent_watch.start() is False)
    os.environ[parent_watch.ENV_VAR] = "999999999"
    check("a FRAGMENTA_PARENT_PID that doesn't exist is ignored", parent_watch.start() is False)
    os.environ.pop(parent_watch.ENV_VAR)

    print(f"\n{6 - failures}/6 passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
