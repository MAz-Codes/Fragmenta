#!/usr/bin/env python3
"""Fragmenta native launcher (stdlib-only).

This is the tiny entry point that PyInstaller freezes into the shipped
executable (`Fragmenta.app` on macOS, `fragmenta.exe` on Windows). It does
NOT contain torch or any app dependency — it only:

  1. locates the bundled standalone Python 3.14 and the app code (the
     "payload") next to itself,
  2. sets ``FRAGMENTA_PACKAGED=1`` so install.py / config.py resolve the
     writable user-data dir,
  3. runs ``install.py --preflight`` (disk, internet, OS, GPU driver), so a
     problem shows up before a long install rather than halfway through it,
  4. runs ``<bundled-python> install.py --launch`` — which builds the venv on
     first run (idempotent stamp afterwards) and starts the app,
  5. shows a lightweight first-run progress splash while that work happens, so
     the user sees live status instead of a silently-bouncing dock icon. If
     setup fails it turns into an error window: what went wrong, plus
     [Retry] [Open log] [Copy diagnostics] [Quit].

``--self-test`` skips the window: it runs ``install.py --self-test`` and exits 0
or not, so a build can be checked without anyone clicking anything.

First-run setup (build venv → pip-install torch/SA3 → download models) takes
minutes, during which no app window exists yet. To keep the app responsive and
informative we pipe the child's output, forward it to our own stdout (so a
terminal/Console launch still shows everything), and — only if startup is slower
than ``SPLASH_AFTER_SECONDS`` — pop a Tkinter splash with an indeterminate
progress bar and a live status line. The splash auto-dismisses as soon as
start.py prints ``UI_READY_SENTINEL`` (backend healthy, window about to appear),
so warm launches never flash it and the handoff is seamless.

Everything heavy (torch, SA3, flash-attn) is pip-installed by install.py at
first run, so this launcher and its frozen binary stay small (stdlib + Tk only).

Layout it expects (see packaging/assemble.py), with no version in any name:

    <bundle>/
    ├── runtime/python/     standalone CPython (bin/python3 | python.exe)
    ├── runtime/uv[.exe]    install.py's installer
    └── payload/            install.py  start.py  locks/  app/  vendor/ …

On macOS the launcher exe lives in ``Fragmenta.app/Contents/MacOS/`` and the
bundle is ``Fragmenta.app/Contents/Resources/fragmenta/`` (its own folder, apart
from PyInstaller's files); on Windows the bundle is the install directory,
beside the exe.
"""
from __future__ import annotations

import collections
import json
import math
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

# Printed by start.py once the backend is healthy and the window is opening.
# Must stay in sync with start.py:announce_ui_ready().
UI_READY_SENTINEL = "__FRAGMENTA_UI_READY__"

# Only show the splash if the app isn't ready within this many seconds, so fast
# (warm) launches never flash a splash that immediately disappears.
SPLASH_AFTER_SECONDS = 2.5

# Child output kept for the failure log, and how much of it is searched for the
# reason and copied with the diagnostics.
TAIL_LINES = 2000
CLASSIFY_LINES = 60
DIAGNOSTIC_LINES = 40
PREFLIGHT_TIMEOUT = 90

# The first group matching the end of the child's output decides. Certificate
# errors come before "network" because uv reports them as failed fetches too.
_FAILURE_PATTERNS = (
    ("disk", r"no space left|not enough space on the disk|os error 112|enospc",
     "The disk is full. Free up some space and try again."),
    ("certificate", r"certificate_verify_failed|invalid peer certificate|unknownissuer|self[- ]signed certificate",
     "A security certificate was rejected, usually by a company proxy or antivirus. "
     "Try again, or ask whoever runs your network."),
    ("download", r"hash mismatch|do not match the hashes",
     "A download arrived damaged. Try again."),
    ("network", r"failed to fetch|error sending request|dns error|failed to lookup|name or service not known"
                r"|name resolution|getaddrinfo failed|connection (refused|reset|aborted)|connection attempt failed"
                r"|timed out|network is unreachable|no route to host|max retries exceeded"
                r"|could not find a version that satisfies",
     "Couldn't reach the download servers. Check your internet connection, firewall or proxy, and try again."),
)
_GENERIC_FAILURE = "Something went wrong while starting Fragmenta. The log has the details."

# Brand palette (matches start.py's window background).
_BG = "#F2EDE1"
_FG = "#35392F"
_SUBFG = "#66625B"
_ACCENT = "#A0B2D5"
_ACCENT_HOVER = "#8EA2CA"
_CARD = "#F8F7F1"
_CONTROL = "#EEE9E0"
_CONTROL_HOVER = "#E4DED2"
_DISABLED = "#908C84"
# The system's own font: the bundled Tk can't load the app's fonts on Linux. Its
# fonts there also lack the ellipsis and the long dash (it draws symbols instead),
# so text shown in the window sticks to plain punctuation.
_FONT = {"win32": "Segoe UI", "darwin": "Helvetica Neue"}.get(sys.platform, "Helvetica")

# The app icon at 60 and 120 px (PNG, base64), from app/frontend/public/fragmenta_icon_1024.png.
# Inline so every frozen build has it without a data file.
_LOGO_60 = (
    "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"
)
_LOGO_120 = (
    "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"
)


def _bundle_root() -> Path:
    """Directory holding runtime/ and payload/."""
    override = os.environ.get("FRAGMENTA_BUNDLE")
    if override:
        return Path(override).resolve()

    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).resolve()
        # macOS .app: …/Contents/MacOS/fragmenta  ->  …/Contents/Resources/fragmenta
        if sys.platform == "darwin" and exe.parent.name == "MacOS":
            return exe.parent.parent / "Resources" / "fragmenta"
        # Windows / Linux one-dir: the bundle sits beside the launcher exe.
        return exe.parent

    # Not frozen (running this script directly, e.g. local testing): assume the
    # bundle is the directory this file lives in. Override with FRAGMENTA_BUNDLE.
    return Path(__file__).resolve().parent


def _bundled_python(bundle: Path) -> Path:
    if os.name == "nt":
        return bundle / "runtime" / "python" / "python.exe"
    return bundle / "runtime" / "python" / "bin" / "python3"


def _child_env() -> dict:
    env = {**os.environ, "FRAGMENTA_PACKAGED": "1", "PYTHONIOENCODING": "utf-8"}
    if sys.platform == "darwin":
        # Python would otherwise write .pyc files inside the app, which breaks its
        # signature, and macOS then calls the app damaged. Same folder as
        # install.py's data dir. Not on Windows: the cache path repeats the source
        # path and would pass Windows' path length limit.
        env["PYTHONPYCACHEPREFIX"] = str(Path.home() / "Library" / "Application Support"
                                         / "FragmentaDesktop" / "cache" / "pycache")
    return env


# Held while Fragmenta runs, so the Windows installer can tell it's open.
_WINDOWS_MUTEX = "FragmentaLauncherMutex"


def _hold_windows_mutex() -> object:
    if os.name != "nt":
        return None
    try:
        import ctypes
        return ctypes.windll.kernel32.CreateMutexW(None, False, _WINDOWS_MUTEX)
    except Exception as exc:
        _dbg(f"could not create the mutex: {exc}")
        return None


# Same ID as start.py's WINDOWS_APP_ID and the installer's shortcuts, so the
# first-install window and the app window share one taskbar button with
# Fragmenta's name and icon.
_WINDOWS_APP_ID = "Fragmenta.Desktop.1"


def _set_windows_app_id() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(_WINDOWS_APP_ID)
    except Exception as exc:
        _dbg(f"could not set the AppUserModelID: {exc}")


_DOWNLOAD_STATUS = "Downloading components..."
# Which of the four first-install steps each status belongs to.
_STEPS = {
    "Checking your system...": 1,
    "Creating Python environment...": 1,
    "Preparing package installer...": 1,
    _DOWNLOAD_STATUS: 2,
    "Installing components...": 3,
    "Installing audio model tools...": 3,
    "Verifying installation...": 3,
    "Starting Fragmenta...": 4,
}
_STEP_COUNT = 4
# How much of the packages folder must be there before the bar and the time left
# are trusted, and how far back the download speed is averaged.
ETA_MIN_SECONDS = 8
ETA_WINDOW_SECONDS = 30


def _dir_bytes(path: Path) -> int:
    """Bytes of every file under ``path``. Files that vanish mid-walk (the
    installer moves them around) just don't count."""
    total, stack = 0, [str(path)]
    while stack:
        try:
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def _amount_text(done: int, total: int) -> str:
    return f"{min(done, total) / 1e9:.1f} of {total / 1e9:.1f} GB"


def _time_left_text(samples: "list[tuple[float, int]]", total: int) -> str:
    """"about 6 min left" from (time, bytes) samples, or "" while there's too
    little to go on or nothing is arriving."""
    if len(samples) < 2:
        return ""
    end_time, end_bytes = samples[-1]
    recent = [sample for sample in samples if end_time - sample[0] <= ETA_WINDOW_SECONDS]
    start_time, start_bytes = recent[0]
    if end_time - start_time < ETA_MIN_SECONDS or end_bytes <= start_bytes or end_bytes >= total:
        return ""
    seconds = (total - end_bytes) / ((end_bytes - start_bytes) / (end_time - start_time))
    if seconds < 60:
        return "less than a minute left"
    minutes = math.ceil(seconds / 60)
    if minutes < 100:
        return f"about {minutes} min left"
    return f"about {round(minutes / 60)} hours left"


class _Sizer:
    """Measures a folder every few seconds on its own thread; ``samples`` holds
    (monotonic time, bytes). A slow disk is measured less often."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.samples: "collections.deque[tuple[float, int]]" = collections.deque(maxlen=64)
        self._stop = threading.Event()
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            size = _dir_bytes(self.path)
            took = time.monotonic() - started
            self.samples.append((time.monotonic(), size))
            self._stop.wait(max(2.0, 4 * took))

    def stop(self) -> None:
        self._stop.set()


def _status_from_line(line: str) -> "str | None":
    """Map a raw child-output line to a friendly splash status, or None to keep
    the current one. Recognises install.py's curated ``[install]`` messages plus
    a couple of pip milestones; anything else leaves the status unchanged."""
    low = line.lower()
    if "creating virtual environment" in low or "refreshing the venv" in low:
        return "Creating Python environment..."
    if "ensurepip" in low or "upgrade pip" in low:
        return "Preparing package installer..."
    if "installing dependencies" in low or "syncing to locks" in low:
        return _DOWNLOAD_STATUS
    # uv prints "Downloading torch (...)"; pip "Collecting torch==..."
    if re.search(r"(downloading|collecting) torch\b", low):
        return _DOWNLOAD_STATUS
    if re.match(r"\s*(prepared|installed) \d+ packages", low):
        return "Installing components..."
    if line.startswith("[preflight]"):
        return "Checking your system..."
    # install.py's own line only: uv names every package it downloads, this one too.
    if line.startswith("[install]") and "laion-clap" in low:
        return "Installing audio model tools..."
    if "verifying key packages" in low:
        return "Verifying installation..."
    if "starting fragmenta" in low or "dependencies already up to date" in low:
        return "Starting Fragmenta..."
    return None


def _echo(line: str) -> None:
    """Forward a child line to our stdout when there is one. In a Finder-launched
    --windowed build sys.stdout can be None; never let that crash the reader."""
    out = sys.stdout
    if out is None:
        return
    try:
        out.write(line)
        out.flush()
    except Exception:
        pass


def _macos_hide_dock_icon() -> None:
    """Drop this launcher's Dock icon. It's marked LSUIElement (UI agent) in the
    .app Info.plist, but Tk's macOS startup forces the process to a 'regular'
    (Dock-showing) activation policy, re-adding the icon. Override it back to
    'accessory' at runtime so only the real app window's (child) process shows in
    the Dock. stdlib-only via ctypes + the Obj-C runtime; best-effort (any failure
    just leaves the icon — never crashes)."""
    if sys.platform != "darwin":
        return
    try:
        import ctypes

        objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        msg = objc.objc_msgSend

        # app = [NSApplication sharedApplication]   (id)
        msg.restype = ctypes.c_void_p
        msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        app = msg(objc.objc_getClass(b"NSApplication"),
                  objc.sel_registerName(b"sharedApplication"))
        # [app setActivationPolicy:NSApplicationActivationPolicyAccessory(=1)] (BOOL)
        msg.restype = ctypes.c_bool
        msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
        msg(app, objc.sel_registerName(b"setActivationPolicy:"), 1)
    except Exception as exc:
        _dbg(f"could not set accessory policy: {exc}")


def _dbg(msg: str) -> None:
    """Diagnostic line to stderr (visible when launched from a terminal, e.g.
    .../Contents/MacOS/fragmenta). No-ops in a Finder-launched --windowed build
    where stderr is None, so it never interferes with normal use."""
    err = sys.stderr
    if err is None:
        return
    try:
        err.write(f"[launcher] {msg}\n")
        err.flush()
    except Exception:
        pass


def _classify_failure(lines: "list[str]") -> "tuple[str, str]":
    """(code, friendly message) for a child that failed, from its last output."""
    text = "\n".join(lines[-CLASSIFY_LINES:]).lower()
    for code, pattern, message in _FAILURE_PATTERNS:
        if re.search(pattern, text):
            return code, message
    return "unknown", _GENERIC_FAILURE


def _run_preflight(python: Path, install_py: Path, env: dict, full: bool = False) -> "dict | None":
    """install.py's preflight report, or None if it couldn't run: a broken check
    must not stop the app, so the caller just carries on."""
    # A windowed launcher would otherwise flash a console for this short run.
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    cmd = [str(python), str(install_py), "--preflight"] + (["--full"] if full else [])
    try:
        out = subprocess.run(cmd, cwd=str(install_py.parent), env=env, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=PREFLIGHT_TIMEOUT, **flags)
        report = json.loads(out.stdout)
    except Exception as exc:
        _dbg(f"preflight didn't run: {exc}")
        return None
    return report if isinstance(report, dict) else None


class _Run:
    """One try at starting the app, on a worker thread: preflight, then
    ``install.py --launch``. Pipes the child so the window can follow its progress
    and everything still reaches our stdout. Posts to ``q``: ('line', text),
    ('warning', None), ('ready', None), ('failed', None) with ``failure`` set, or
    ('exit', code)."""

    def __init__(self, bundle: Path) -> None:
        self.bundle = bundle
        self.q: "queue.Queue" = queue.Queue()
        self.ready = threading.Event()
        self.tail: "collections.deque[str]" = collections.deque(maxlen=TAIL_LINES)
        self.report: "dict | None" = None
        self.warnings: "list[str]" = []
        self.failure: "dict | None" = None
        self.returncode = 0
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _note(self, line: str) -> None:
        _echo(line + "\n")
        self.tail.append(line + "\n")

    def _fail(self, code: str, message: str, returncode: int = 1) -> None:
        self.returncode = returncode
        self.failure = {"code": code, "message": message, "log": self._write_failure_log(code, message)}
        self.q.put(("failed", None))

    def _write_failure_log(self, code: str, message: str) -> "str | None":
        # install.py's own log stops where start.py takes over, so keep everything
        # this try printed in one file for [Open log].
        log_dir = (self.report or {}).get("log_dir")
        if not log_dir:
            return None
        path = Path(log_dir) / "startup-failure.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{code}: {message}\n\n" + "".join(self.tail), encoding="utf-8")
        except OSError as exc:
            _dbg(f"could not write {path}: {exc}")
            return None
        return str(path)

    def _work(self) -> None:
        try:
            self._start_app()
        except Exception as exc:
            self._note(f"[launcher] {exc!r}")
            self._fail("unknown", _GENERIC_FAILURE)

    def _start_app(self) -> None:
        payload = self.bundle / "payload"
        python = _bundled_python(self.bundle)
        install_py = payload / "install.py"

        missing = [str(p) for p in (python, install_py) if not p.exists()]
        if missing:
            self._note("Missing: " + ", ".join(missing))
            self._fail("corrupt", "Fragmenta's installation is damaged. Please reinstall it.", returncode=2)
            return
        # macOS runs an app opened straight from the disk image or Downloads from a
        # random read-only copy, which moves with every launch.
        if sys.platform == "darwin" and "/AppTranslocation/" in str(self.bundle):
            self._fail("moved", "Drag Fragmenta into your Applications folder, then open it from there.",
                       returncode=2)
            return

        env = _child_env()

        self.q.put(("line", "[preflight] checking\n"))
        self.report = _run_preflight(python, install_py, env)
        if self.report:
            for text in self.report.get("notes", []) + self.report.get("warnings", []):
                self._note(f"[preflight] {text}")
            self.warnings = list(self.report.get("warnings", []))
            if self.warnings:
                self.q.put(("warning", None))
            failures = self.report.get("failures", [])
            if failures:
                message = "\n\n".join(f["message"] for f in failures)
                self._note(f"[preflight] {message}")
                self._fail(failures[0]["code"], message)
                return

        # start.py opens the real window; this thread stays alive (draining the
        # child's output) for the whole app session. On Windows the child gets a
        # hidden console, which everything it starts shares, so no console window
        # stays open beside the app.
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        proc = subprocess.Popen(
            [str(python), str(install_py), "--launch"],
            cwd=str(payload),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **flags,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            _echo(line)
            if UI_READY_SENTINEL in line:
                if not self.ready.is_set():
                    _dbg("readiness sentinel received from child")
                    self.ready.set()
                    self.q.put(("ready", None))
            elif not self.ready.is_set():
                self.tail.append(line)
                self.q.put(("line", line))
        self.returncode = proc.wait()

        if self.ready.is_set() or self.returncode == 0:
            self.q.put(("exit", self.returncode))
            return
        # An ordinary launch skipped the slow checks; they may name the cause, and
        # the diagnostics want the GPU and driver.
        if not (self.report or {}).get("full"):
            self.report = _run_preflight(python, install_py, env, full=True) or self.report
        code, message = _classify_failure(list(self.tail))
        self._fail(code, message, self.returncode)


def _self_test(bundle: Path) -> int:
    python = _bundled_python(bundle)
    install_py = bundle / "payload" / "install.py"
    missing = [str(p) for p in (python, install_py) if not p.exists()]
    if missing:
        _dbg("self-test: damaged install, missing " + ", ".join(missing))
        return 2
    try:
        import tkinter  # noqa: F401  (a frozen build must carry the window's toolkit)
    except Exception as exc:
        _dbg(f"self-test: no Tk in this build: {exc!r}")
        return 3
    env = _child_env()
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    proc = subprocess.Popen([str(python), str(install_py), "--self-test"], cwd=str(install_py.parent), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1, **flags)
    assert proc.stdout is not None
    for line in proc.stdout:
        _echo(line)
    return proc.wait()


def _diagnostics(run: _Run) -> str:
    """Plain text for the clipboard, to paste into a bug report."""
    try:
        manifest = json.loads((run.bundle / "payload" / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {}
    report = run.report or {}
    system = report.get("system", {})
    failure = run.failure or {}
    bundled = (manifest.get("python") or {}).get("version")
    lines = [
        f"Fragmenta {manifest.get('version') or system.get('version') or 'unknown'}",
        f"Commit: {manifest.get('commit', 'unknown')}",
        f"Target: {manifest.get('target', 'unknown')}",
        f"OS: {system.get('os') or platform.platform()}",
        f"Arch: {system.get('arch') or platform.machine()}",
        f"Python: {system.get('python') or bundled or 'unknown'}",
        f"Lock: {system.get('lock')} sha256 {system.get('lock_sha256')}",
        f"GPU: {system.get('gpu', 'none found')}, driver {system.get('driver', 'n/a')}",
        f"Free disk: {system.get('disk_free_gb', 'unknown')} GB",
        f"Download servers: {system.get('hosts', 'not checked')}",
        f"Install needed: {report.get('install_needed', 'unknown')}",
        f"Problem: {failure.get('code', 'none')}: {failure.get('message', '')}",
        f"Exit code: {run.returncode}",
        f"Log: {failure.get('log')}",
        "",
        "Last output:",
        *(line.rstrip("\n") for line in list(run.tail)[-DIAGNOSTIC_LINES:]),
    ]
    return "\n".join(lines).replace(str(Path.home()), "~")


def _open_path(path: str) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
    except Exception as exc:
        _dbg(f"could not open {path}: {exc}")


def _drain_until_ready(q: "queue.Queue", timeout: float) -> "tuple[str, str]":
    """Phase 1 — wait up to ``timeout`` for readiness (warm start) without a
    splash, tracking the latest friendly status so the splash (if needed) starts
    from the right text. Returns (kind, status) where kind is
    'ready' | 'failed' | 'exit' | 'timeout'."""
    deadline = time.monotonic() + timeout
    status = "Starting Fragmenta..."
    while time.monotonic() < deadline:
        try:
            kind, payload = q.get(timeout=0.1)
        except queue.Empty:
            continue
        if kind in ("ready", "failed", "exit"):
            return kind, status
        if kind == "line":
            mapped = _status_from_line(payload)
            if mapped:
                status = mapped
    return "timeout", status


def _rgb(colour: str) -> "tuple[int, int, int]":
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _shape_rows(w: int, h: int, radius: float, fill: str, bg: str, shadow: int = 0) -> "list[str]":
    """A rounded rectangle on a solid background, as rows of colours for a Tk
    image. Smoothed here because Tk draws jagged curves on Linux and Windows.
    ``shadow`` keeps that many px around the shape for a soft drop shadow."""
    fill_rgb, bg_rgb, ink_rgb = _rgb(fill), _rgb(bg), _rgb(_FG)
    half_w, half_h = (w - 2 * shadow) / 2, (h - 2 * shadow) / 2
    drop = shadow / 4

    def edge_distance(qx: float, qy: float) -> float:
        return ((max(qx, 0) ** 2 + max(qy, 0) ** 2) ** 0.5 + min(max(qx, qy), 0)) - radius

    rows: "dict[tuple[float, float], str]" = {}
    out = []
    for y in range(h):
        py = y + 0.5 - h / 2
        qy = abs(py) - (half_h - radius)
        qy_shadow = abs(py - drop) - (half_h - radius)
        # Rows well inside the shape are all the same, so draw each only once.
        key = (max(qy, -1.0), max(qy_shadow, -float(shadow) - 1))
        if key not in rows:
            pixels = []
            for x in range(w):
                qx = abs(x + 0.5 - w / 2) - (half_w - radius)
                cover = min(1.0, max(0.0, 0.5 - edge_distance(qx, qy)))
                dark = 0.0
                if shadow:
                    dark = 0.10 * min(1.0, max(0.0, 1 - edge_distance(qx, qy_shadow) / shadow)) ** 2
                pixels.append("#%02x%02x%02x" % tuple(
                    round((b + (i - b) * dark) * (1 - cover) + f * cover)
                    for b, i, f in zip(bg_rgb, ink_rgb, fill_rgb)))
            rows[key] = " ".join(pixels)
        out.append(rows[key])
    return out


def _run_window(run: _Run, initial_status: str) -> "_Run | None":
    """Phase 2 — show the progress splash until the app is ready. If setup fails,
    the same window turns into the error screen, and Retry starts a new _Run.
    Returns the last _Run, or None if there's no way to show a window (no Tk, or
    no usable display), in which case the caller just waits with the output
    still streaming to stdout."""
    try:
        import tkinter as tk
        import tkinter.font as tkfont
        root = tk.Tk()
    except Exception as exc:
        _dbg(f"no window available: {exc}")
        return None

    root.title("Fragmenta")
    root.configure(bg=_CARD)
    root.resizable(False, False)
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    canvas = tk.Canvas(root, bg=_CARD, highlightthickness=0, bd=0)
    canvas.pack(fill="both", expand=True)

    try:
        root.attributes("-topmost", True)
        # The launcher should add no Dock icon (the real app window is a separate
        # process). Tk forces a Dock-showing policy at startup, so override it back
        # to accessory now and again shortly after the window maps (Tk can
        # re-assert it on show). Agent windows don't auto-front, so lift() too.
        root.lift()
        _macos_hide_dock_icon()
        root.after(200, _macos_hide_dock_icon)
    except Exception:
        pass

    # Tk sizes text in points, so on a scaled desktop (a 4K screen at 125% runs
    # Tk at 192 dpi) the text grows; the layout is in pixels and grows with it.
    # macOS lays out in points too, so it needs nothing.
    ui = 1.0 if sys.platform == "darwin" else max(1.0, float(root.tk.call("tk", "scaling")) * 72 / 96)

    def px(value: float) -> int:
        return round(value * ui)

    # The window is the card: the system's own frame is around it already.
    margin, padding = 0, px(36)
    wordmark_font = tkfont.Font(family=_FONT, size=22, weight="bold")
    title_font = tkfont.Font(family=_FONT, size=20, weight="bold")
    body_font = tkfont.Font(family=_FONT, size=13)
    small_font = tkfont.Font(family=_FONT, size=11)
    button_font = tkfont.Font(family=_FONT, size=12, weight="bold")

    images: "dict[tuple, tk.PhotoImage]" = {}
    try:
        logo = tk.PhotoImage(master=root, data=_LOGO_120 if ui >= 1.5 else _LOGO_60)
    except tk.TclError as exc:  # a Tk without PNG support: the window does without
        _dbg(f"no logo: {exc}")
        logo = None

    def shape(w: int, h: int, radius: float, fill: str, bg: str, blur: int = 0) -> "tk.PhotoImage":
        key = (w, h, radius, fill, bg, blur)
        if key not in images:
            image = tk.PhotoImage(master=root, width=w, height=h)
            image.put(" ".join("{" + row + "}" for row in _shape_rows(w, h, radius, fill, bg, blur)))
            images[key] = image
        return images[key]

    def place_window(w: int, h: int) -> None:
        canvas.configure(width=w, height=h)
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 3}")

    # macOS Aqua Tk needs a real mainloop() to stay responsive (a bare
    # root.update() loop leaves the window frozen). The dismiss races the app's
    # webview window stealing focus — once this launcher is in the background
    # macOS App Nap throttles its Tk timers and a late dismiss stalls. So poll
    # tightly and hide the window the instant we see readiness, while this
    # process is still frontmost. start.py also yields briefly after printing the
    # readiness sentinel (packaged mode) to guarantee that head start.
    state = {"run": run, "done": False, "status": initial_status, "showing": None, "started": time.monotonic(),
             "sizer": None, "determinate": False}

    def install() -> "dict | None":
        """What a first install is expected to download, if that is what this
        run is doing and the preflight said how much and where."""
        report = state["run"].report or {}
        if report.get("first_install") and report.get("install_bytes") and report.get("packages_dir"):
            return report
        return None

    def step() -> int:
        return _STEPS.get(state["status"], 0)

    def shown_status() -> str:
        if install() and step():
            return f"Step {step()} of {_STEP_COUNT}: {state['status']}"
        return state["status"]

    def stop_sizer() -> None:
        if state["sizer"]:
            state["sizer"].stop()
        state["sizer"], state["determinate"] = None, False

    def close() -> None:
        try:
            root.destroy()
        except tk.TclError:
            pass

    def close_when_app_quits() -> None:
        if state["run"].thread.is_alive():
            root.after(500, close_when_app_quits)
        else:
            close()

    def finish(reason: str) -> None:
        if state["done"]:
            return
        state["done"] = True
        stop_sizer()
        _dbg(f"window dismissing ({reason})")
        try:
            root.withdraw()
        except tk.TclError:
            pass
        if reason == "ready":
            # Keep the event loop running, window hidden, for as long as the app
            # does. Leaving it here (destroy, then wait for the app) left the window
            # on screen in the packaged Mac app, frozen and "not responding".
            close_when_app_quits()
        else:
            close()

    def set_status(text: str) -> None:
        before = step()
        state["status"] = text
        if install() and step() != before:
            if step() > 2:
                stop_sizer()
            draw_progress()  # the note and the bar change with the step
        else:
            canvas.itemconfigure("status", text=shown_status())

    def animate() -> None:
        if state["done"] or state["showing"] != "progress":
            return
        if canvas.find_withtag("glider"):
            elapsed = time.monotonic() - state["started"]
            phase = (1 - math.cos(elapsed * math.pi)) / 2
            left, top, travel = state["bar"]
            canvas.coords("glider", left + travel * phase, top)
        root.after(16, animate)

    def downloaded() -> "tuple[int, int] | None":
        """(bytes so far, bytes expected) once the packages folder has started to
        fill; None before that, and for anything but a first install."""
        report, sizer = install(), state["sizer"]
        if not (report and sizer and sizer.samples and sizer.samples[-1][1] > 0):
            return None
        return sizer.samples[-1][1], int(report["install_bytes"])

    def follow_download() -> None:
        """Twice a second while the window shows progress: move the bar and the
        numbers under it along with the packages folder."""
        if state["done"]:
            return
        if state["showing"] == "progress":
            report = install()
            if report and step() == 2 and not state["sizer"]:
                state["sizer"] = _Sizer(report["packages_dir"])
            progress = downloaded()
            if progress and not state["determinate"]:
                state["determinate"] = True
                draw_progress()
            elif progress:
                done, total = progress
                left, top, track_w, bar_h = state["track"]
                fill_w = max(bar_h, round(track_w * min(done / total, 0.98)))
                canvas.itemconfigure("fill", image=shape(fill_w, bar_h, bar_h / 2, _ACCENT, _CONTROL))
                canvas.itemconfigure("amount", text=_amount_text(done, total))
                canvas.itemconfigure("eta", text=_time_left_text(list(state["sizer"].samples), total))
        root.after(500, follow_download)

    def note() -> str:
        report = install()
        if not report:
            return ""
        if step() > 2:
            return "Almost done. The first start can take a minute or two."
        return (f"First-time setup installs about {report['install_bytes'] / 1e9:.1f} GB. This happens once."
                "\nKeep this window open. You can keep using your computer.")

    def draw_progress() -> None:
        canvas.delete("all")
        w, inner = px(500), margin + padding
        track_w, glider_w, bar_h = w - 2 * inner, px(96), px(8)
        y = px(30)
        if logo:
            canvas.create_image(w // 2, y, anchor="n", image=logo)
            y += logo.height() + px(12)
        item = canvas.create_text(w // 2, y, anchor="n", text="Fragmenta", font=wordmark_font, fill=_FG)
        y = canvas.bbox(item)[3] + px(8)
        item = canvas.create_text(w // 2, y, anchor="n", text=shown_status(), font=body_font, fill=_SUBFG,
                                  tags="status")
        y = canvas.bbox(item)[3] + px(16)
        left, top = inner, y
        canvas.create_image(left, top, anchor="nw", image=shape(track_w, bar_h, bar_h / 2, _CONTROL, _CARD))
        state["bar"], state["track"] = (left, top, track_w - glider_w), (left, top, track_w, bar_h)
        progress = downloaded() if state["determinate"] else None
        if progress:
            done, total = progress
            fill_w = max(bar_h, round(track_w * min(done / total, 0.98)))
            canvas.create_image(left, top, anchor="nw", tags="fill",
                                image=shape(fill_w, bar_h, bar_h / 2, _ACCENT, _CONTROL))
            y = top + bar_h + px(8)
            canvas.create_text(left, y, anchor="nw", text=_amount_text(done, total), font=small_font,
                               fill=_SUBFG, tags="amount")
            item = canvas.create_text(left + track_w, y, anchor="ne", font=small_font, fill=_SUBFG, tags="eta",
                                      text=_time_left_text(list(state["sizer"].samples), total))
            y = canvas.bbox(item)[3]
        else:
            canvas.create_image(left, top, anchor="nw", tags="glider",
                                image=shape(glider_w, bar_h, bar_h / 2, _ACCENT, _CONTROL))
            y = top + bar_h
        for text in filter(None, [note(), "\n".join(state["run"].warnings)]):
            item = canvas.create_text(w // 2, y + px(16), anchor="n", text=text, width=track_w, justify="center",
                                      font=small_font, fill=_SUBFG)
            y = canvas.bbox(item)[3]
        place_window(w, y + px(30))

    def show_progress(status: str) -> None:
        state["status"] = status
        root.unbind("<Return>")
        root.unbind("<Escape>")
        canvas.configure(cursor="")
        try:
            root.attributes("-topmost", True)
        except tk.TclError:
            pass
        draw_progress()
        was_animating = state["showing"] == "progress"
        state["showing"] = "progress"
        if not was_animating:
            animate()

    def button_width(label: str) -> int:
        return max(px(92), button_font.measure(label) + px(40))

    def add_button(x: int, y: int, label: str, command, primary: bool = False, enabled: bool = True) -> int:
        """A pill drawn at x, y; returns where the next one can start."""
        w, h = button_width(label), px(38)
        fill, hover = (_ACCENT, _ACCENT_HOVER) if primary else (_CONTROL, _CONTROL_HOVER)
        rest_image, hover_image = shape(w, h, h / 2, fill, _CARD), shape(w, h, h / 2, hover, _CARD)
        tag = "button-" + label.split()[0].lower()
        pill = canvas.create_image(x, y, anchor="nw", image=rest_image, tags=tag)
        canvas.create_text(x + w // 2, y + h // 2, text=label, font=button_font, tags=(tag, tag + "-label"),
                           fill=_FG if enabled else _DISABLED)
        if enabled:
            def enter(_event) -> None:
                canvas.itemconfigure(pill, image=hover_image)
                canvas.configure(cursor="hand2")

            def leave(_event) -> None:
                canvas.itemconfigure(pill, image=rest_image)
                canvas.configure(cursor="")

            canvas.tag_bind(tag, "<Enter>", enter)
            canvas.tag_bind(tag, "<Leave>", leave)
            # After the click's own binding returns: Quit and Retry remove this
            # very item, and destroying the window from inside its binding crashes Tk.
            canvas.tag_bind(tag, "<ButtonRelease-1>", lambda _event: root.after(0, command))
        return x + w + px(8)

    def show_error() -> None:
        failure = state["run"].failure or {}
        state["showing"] = "error"
        canvas.delete("all")
        canvas.configure(cursor="")
        inner = margin + padding
        labels = ("Retry", "Open log", "Copy diagnostics", "Quit")
        width = max(px(620), sum(button_width(label) + px(8) for label in labels) - px(8) + 2 * inner)
        canvas.create_text(inner, inner + px(2), anchor="nw", text="Fragmenta couldn't start",
                           font=title_font, fill=_FG)
        message = canvas.create_text(inner, inner + px(46), anchor="nw", width=width - 2 * inner,
                                     text=failure.get("message", _GENERIC_FAILURE), font=body_font, fill=_SUBFG)
        y = canvas.bbox(message)[3] + px(22)
        x = add_button(inner, y, "Retry", retry, primary=True)
        x = add_button(x, y, "Open log", open_log, enabled=bool(failure.get("log")))
        x = add_button(x, y, "Copy diagnostics", copy_diagnostics)
        add_button(x, y, "Quit", lambda: finish("quit"))
        place_window(width, y + px(38) + inner)
        root.bind("<Return>", lambda _event: retry())
        root.bind("<Escape>", lambda _event: finish("quit"))
        try:
            # Stay out of the way of the log it can open.
            root.attributes("-topmost", False)
        except tk.TclError:
            pass
        _dbg(f"error shown: {failure.get('code')}")

    def poll() -> None:
        current = state["run"]
        try:
            while True:
                kind, payload = current.q.get_nowait()
                if kind == "ready":
                    finish("ready")
                    return
                if kind == "exit":
                    finish("child exited")
                    return
                if kind == "failed":
                    show_error()
                    return
                if kind == "warning":
                    draw_progress()
                if kind == "line":
                    mapped = _status_from_line(payload)
                    if mapped:
                        set_status(mapped)
        except queue.Empty:
            pass
        if not state["done"]:
            root.after(30, poll)

    def retry() -> None:
        stop_sizer()
        state["run"] = _Run(state["run"].bundle)
        show_progress("Starting Fragmenta...")
        root.after(0, poll)

    def open_log() -> None:
        log = (state["run"].failure or {}).get("log")
        if log:
            _open_path(log)

    def copy_diagnostics() -> None:
        root.clipboard_clear()
        root.clipboard_append(_diagnostics(state["run"]))
        root.update()
        canvas.itemconfigure("button-copy-label", text="Copied")
        root.after(1500, lambda: canvas.itemconfigure("button-copy-label", text="Copy diagnostics"))

    if run.failure:
        show_error()
    else:
        show_progress(initial_status)
        root.after(0, poll)
    root.after(500, follow_download)
    _dbg("window shown")
    root.mainloop()
    _dbg("window closed")
    return state["run"]


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return _self_test(_bundle_root())

    mutex = _hold_windows_mutex()  # noqa: F841  (released when the process exits)
    _set_windows_app_id()
    run = _Run(_bundle_root())

    # Phase 1: warm launches reach readiness fast — don't flash a splash.
    kind, status = _drain_until_ready(run.q, SPLASH_AFTER_SECONDS)

    # Phase 2: slow / first run, or it already failed.
    if kind in ("timeout", "failed"):
        run = _run_window(run, status) or run

    run.thread.join()
    if run.failure:
        _dbg(f"failed: {run.failure['message']}")
        _dbg(f"log: {run.failure['log']}")
    return run.returncode


if __name__ == "__main__":
    raise SystemExit(main())
