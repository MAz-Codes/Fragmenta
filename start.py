import argparse
import inspect
import json
import os
import re
import requests
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from app.core.code_stamp import code_stamp

PROJECT_ROOT = Path(__file__).parent
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 5001
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
HEALTH_ENDPOINT = f"{BACKEND_URL}/api/health"
APP_WM_CLASS = "Fragmenta"
APP_ICON_PATH = PROJECT_ROOT / "app" / "frontend" / "public" / "fragmenta_icon_1024.png"

try:
    ABOUT_VERSION = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip() or "1.0.0"
except Exception:
    ABOUT_VERSION = "1.0.0"
ABOUT_COPYRIGHT = "© 2026 Misagh Azimi · www.misaghazimi.com"
ABOUT_CREDITS = (
    "Local-first text-to-audio: prepare datasets, train, generate and perform "
    "with diffusion models.\n\nMade by the composer and researcher Misagh Azimi."
)

WINDOWS_ICON_PATH = PROJECT_ROOT / "app" / "frontend" / "public" / "fragmenta.ico"
WINDOWS_APP_ID = "Fragmenta.Desktop.1"
WINDOWS_WINDOW_TITLE = "Fragmenta"
CHROMIUM_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "brave-browser",
)
SOURCE_CHROMIUM_USER_DATA_DIR = Path.home() / ".cache" / "fragmenta-chrome-profile"
SOURCE_WEBVIEW_STORAGE_DIR = Path.home() / ".cache" / "fragmenta-webview-profile"
CHROMIUM_USER_DATA_DIR = SOURCE_CHROMIUM_USER_DATA_DIR
CHROMIUM_MIN_SESSION_SECONDS = 15.0
WEBVIEW_STORAGE_DIR = SOURCE_WEBVIEW_STORAGE_DIR
if os.environ.get("FRAGMENTA_PACKAGED") == "1":
    # The installed app keeps its window's storage with the rest of its data, so
    # Uninstall removes it and a source install on the same computer keeps its own.
    from app.core.config import get_config
    CHROMIUM_USER_DATA_DIR = get_config().user_data_dir / "chrome-profile"
    WEBVIEW_STORAGE_DIR = get_config().user_data_dir / "webview-profile"
# The backend exits with this once Uninstall has started; the window then closes.
# Must stay in sync with app/backend/uninstall.py's EXIT_CODE.
UNINSTALL_EXIT_CODE = 86
DESKTOP_ENTRY_PATH = (
    Path.home() / ".local" / "share" / "applications" / "fragmenta.desktop"
)
ICON_COPY_PATH = Path.home() / ".local" / "share" / "icons" / "fragmenta.png"

def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((BACKEND_HOST, port))
            return True
        except OSError:
            return False


def _pick_backend_port(preferred: int = 5001) -> int:
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((BACKEND_HOST, candidate))
                return probe.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free TCP port available for the Fragmenta backend")


def _is_fragmenta_backend(port: int) -> bool:
    try:
        resp = requests.get(
            f"http://{BACKEND_HOST}:{port}/api/health", timeout=1.5
        )
        return resp.status_code == 200 and "components_ready" in resp.json()
    except Exception:
        return False


def _install_sigterm_handler() -> None:
    def _terminate(_signum, _frame):
        raise SystemExit(143)
    try:
        signal.signal(signal.SIGTERM, _terminate)
    except (ValueError, OSError, AttributeError):
        pass


def _terminate_backend_on_port(port: int) -> bool:
    try:
        import psutil
    except ImportError:
        return False
    victim = None
    for proc in psutil.process_iter():
        try:
            for conn in proc.net_connections(kind="tcp"):
                if (conn.status == psutil.CONN_LISTEN and conn.laddr
                        and conn.laddr.port == port):
                    victim = proc
                    break
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        if victim is not None:
            break
    if victim is None:
        return False
    try:
        victim.terminate()
        try:
            victim.wait(timeout=10)
        except psutil.TimeoutExpired:
            victim.kill()
            victim.wait(timeout=5)
    except psutil.NoSuchProcess:
        pass
    except Exception:
        return False

    for _ in range(20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex((BACKEND_HOST, port)) != 0:
                return True
        time.sleep(0.25)
    return False


def _maybe_replace_stale_backend(port: int) -> None:
    try:
        resp = requests.get(
            f"http://{BACKEND_HOST}:{port}/api/health", timeout=1.5
        )
        health = resp.json() or {}
    except Exception:
        return
    running_version = health.get("version")
    running_root = health.get("root")
    running_stamp = health.get("code_stamp")
    if running_version != ABOUT_VERSION:
        reason = (f"is version {running_version or 'unknown (older build)'}, but this "
                  f"installation is {ABOUT_VERSION}")
    elif running_root is None or running_stamp is None:
        reason = "is an older build of this version"
    elif Path(running_root).resolve() != PROJECT_ROOT.resolve():
        reason = f"belongs to another Fragmenta folder ({running_root})"
    elif code_stamp(PROJECT_ROOT) > float(running_stamp) + 1:
        reason = "predates the code on disk (it was updated since the backend started)"
    else:
        return
    print(
        f"The Fragmenta backend already running on port {port} {reason}. "
        f"Restarting it so the app matches the installed code."
    )
    if not _terminate_backend_on_port(port):
        print(
            "Could not stop the old backend automatically — if the app "
            "misbehaves, close the other Fragmenta instance and relaunch."
        )


def configure_backend_endpoint() -> None:
    global BACKEND_PORT, BACKEND_URL, HEALTH_ENDPOINT
    if _port_available(5001):
        BACKEND_PORT = 5001
    elif _is_fragmenta_backend(5001):
        BACKEND_PORT = 5001
        _maybe_replace_stale_backend(5001)
    else:
        BACKEND_PORT = _pick_backend_port()
    BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
    HEALTH_ENDPOINT = f"{BACKEND_URL}/api/health"
    if BACKEND_PORT != 5001:
        print(
            f"Port 5001 is busy with another program; using {BACKEND_URL} "
            "instead. Note: presets, MIDI mappings and fragments saved on 5001 "
            "won't be visible here (browser storage is per-port)."
        )


def announce_ui_ready() -> None:
    print("__FRAGMENTA_UI_READY__", flush=True)
    if os.environ.get("FRAGMENTA_PACKAGED") == "1":
        time.sleep(0.6)


def wait_for_backend(timeout_seconds: int = 60) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if _is_fragmenta_backend(BACKEND_PORT):
            return True
        time.sleep(0.4)
    return False

def _close_on_uninstall(backend: subprocess.Popen, close) -> None:
    """Call ``close`` from a thread once the backend exits for an uninstall."""
    def watch() -> None:
        if backend.wait() == UNINSTALL_EXIT_CODE:
            close()
    threading.Thread(target=watch, daemon=True).start()


def backend_process_running() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((BACKEND_HOST, BACKEND_PORT)) == 0

def start_backend_subprocess(watch_parent: bool = False) -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("FRAGMENTA_LOG_LEVEL", "INFO")
    env["FLASK_HOST"] = BACKEND_HOST
    env["FLASK_PORT"] = str(BACKEND_PORT)
    env.pop("FRAGMENTA_PARENT_PID", None)
    if watch_parent:
        # pywebview mode only: the window lives in this process, so once this
        # process is gone (Cmd+Q on a Mac skips our cleanup) the backend ends
        # itself too: app/core/parent_watch.py. Chromium and browser modes
        # leave it alone, since their window can outlive this process.
        env["FRAGMENTA_PARENT_PID"] = str(os.getpid())
    return subprocess.Popen(
        [sys.executable, "-m", "app.backend.app"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,  # it outlives this terminal and never reads input
    )

def run_browser_mode() -> int:
    backend_process = None
    try:
        if not backend_process_running():
            backend_process = start_backend_subprocess()
            if not wait_for_backend():
                print("Backend failed to start in time.")
                return 1
        announce_ui_ready()

        webbrowser.open(BACKEND_URL)
        print(f"Fragmenta is running at {BACKEND_URL}")
        print("Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
            if backend_process is not None:
                rc = backend_process.poll()
                if rc is not None:
                    print(f"Backend exited (code {rc}); shutting down.")
                    return 1 if rc else 0
            elif not backend_process_running():
                print("The reused backend is no longer running; shutting down.")
                return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if backend_process and backend_process.poll() is None:
            backend_process.terminate()
            try:
                backend_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                backend_process.kill()

def _chromium_install_paths() -> list[str]:
    if sys.platform == "darwin":
        home = Path.home()
        return [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            str(home / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        ]
    if sys.platform == "win32":
        pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        pfx86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        local = os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
        return [
            rf"{pf}\Google\Chrome\Application\chrome.exe",
            rf"{pfx86}\Google\Chrome\Application\chrome.exe",
            rf"{local}\Google\Chrome\Application\chrome.exe",
            rf"{pf}\Chromium\Application\chrome.exe",
            rf"{pf}\Microsoft\Edge\Application\msedge.exe",
            rf"{pfx86}\Microsoft\Edge\Application\msedge.exe",
            rf"{pf}\BraveSoftware\Brave-Browser\Application\brave.exe",
            rf"{pfx86}\BraveSoftware\Brave-Browser\Application\brave.exe",
        ]
    return []


def find_chromium() -> str | None:
    for name in CHROMIUM_CANDIDATES:
        path = shutil.which(name)
        if not path:
            continue
        resolved = os.path.realpath(path)
        if (
            path.startswith("/snap/")
            or resolved.startswith("/snap/")
            or resolved == "/usr/bin/snap"
        ):
            continue
        return path
    for candidate in _chromium_install_paths():
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def wayland_app_id(chromium_path: str) -> str:
    """What the desktop calls the app window on Wayland, where Chromium ignores
    --class: "<browser>-<host>__-<profile>" (GetXdgAppIdForWebApp in Chromium's
    shell_integration_linux.cc). Chrome and Chromium both say "chrome"."""
    browser = "brave" if "brave" in Path(chromium_path).name else "chrome"
    return f"{browser}-{BACKEND_HOST}__-Default"


def ensure_desktop_entry(chromium_path: str) -> None:
    # The icon gets a copy of its own: under an AppImage the code's path changes
    # at every launch, so the entry can't point at it.
    icon_bytes = APP_ICON_PATH.read_bytes()
    if not ICON_COPY_PATH.exists() or ICON_COPY_PATH.read_bytes() != icon_bytes:
        ICON_COPY_PATH.parent.mkdir(parents=True, exist_ok=True)
        ICON_COPY_PATH.write_bytes(icon_bytes)
    # One entry per name the window can have: --class on X11, the browser's own
    # name for it on Wayland. The desktop matches either by file name or by
    # StartupWMClass.
    app_id = wayland_app_id(chromium_path)
    for path, wm_class in ((DESKTOP_ENTRY_PATH, APP_WM_CLASS),
                           (DESKTOP_ENTRY_PATH.with_name(f"{app_id}.desktop"), app_id)):
        contents = (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=Fragmenta\n"
            "Comment=Fine-tune and use text-to-audio models\n"
            f"Icon={ICON_COPY_PATH}\n"
            "Categories=AudioVideo;Audio;\n"
            f"StartupWMClass={wm_class}\n"
            "NoDisplay=true\n"
        )
        if not path.exists() or path.read_text(encoding="utf-8") != contents:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")


def run_chromium_app_mode(chromium_path: str) -> int:
    backend_process = None
    chromium_process = None
    try:
        if not backend_process_running():
            backend_process = start_backend_subprocess()
            if not wait_for_backend():
                print("Backend failed to start in time.")
                return 1
        announce_ui_ready()

        if sys.platform == "linux":
            ensure_desktop_entry(chromium_path)
        bring_over_window_storage(SOURCE_CHROMIUM_USER_DATA_DIR, CHROMIUM_USER_DATA_DIR)
        CHROMIUM_USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        _chromium_show_output_devices(CHROMIUM_USER_DATA_DIR, BACKEND_URL)

        # Sized and scaled from the display, not baked in — this is the
        # default launch path on Linux, so a fixed 1400x850 here is what most
        # users actually get regardless of their monitor.
        screen = detect_screen_size()
        # A desktop that already scales (GNOME at 125%/200%, GDK_SCALE) tells
        # Chromium so itself — forcing our own factor on top shrinks the UI.
        scale = ui_scale_for(screen[0]) if screen and desktop_scale() == 1.0 else 1.0
        # --window-size is in device-independent pixels, so the geometry has
        # to be worked out in the scaled coordinate space, not raw pixels.
        logical = (int(screen[0] / scale), int(screen[1] / scale)) if screen else None
        win_w, win_h, _, _ = _window_geometry(logical)

        launch_args_base = [
            chromium_path,
            f"--app={BACKEND_URL}",
            f"--window-size={win_w},{win_h}",
            "--no-first-run",
            "--no-default-browser-check",
            "--log-level=3",
            "--disable-logging",
        ]
        # Magnify the whole UI natively. This is what actually fixes a 4K
        # panel on an unscaled desktop — it scales layout, type and hit
        # targets together, and unlike a CSS zoom in the page it doesn't
        # depend on the page being able to measure the display.
        if scale != 1.0:
            launch_args_base.insert(2, f"--force-device-scale-factor={scale}")
        if sys.platform == "linux":
            launch_args_base.insert(2, f"--class={APP_WM_CLASS}")
            # 256-frame audio buffer (~5 ms): measured output latency on a
            # PipeWire desktop drops from ~35 ms to ~26 ms, so Link launches
            # need less compensation. 256 frames is a standard, safe size;
            # 128 only saved another 1-2 ms at more risk of crackles.
            launch_args_base.append("--audio-buffer-size=256")

        attempts = [
            (
                "custom profile",
                [
                    *launch_args_base,
                    f"--user-data-dir={CHROMIUM_USER_DATA_DIR}",
                ],
            ),
            ("default profile", launch_args_base),
        ]

        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        uninstalling = threading.Event()

        def close_for_uninstall() -> None:
            uninstalling.set()
            if chromium_process is not None:
                chromium_process.terminate()

        if backend_process is not None:
            _close_on_uninstall(backend_process, close_for_uninstall)

        last_exit_code = 1
        for index, (label, args) in enumerate(attempts):
            launched_at = time.monotonic()
            chromium_process = subprocess.Popen(args, cwd=str(PROJECT_ROOT), **quiet)
            chromium_process.wait()
            if uninstalling.is_set():
                return 0
            elapsed = time.monotonic() - launched_at
            last_exit_code = chromium_process.returncode or 0
            if last_exit_code == 0:
                return 0
            if elapsed >= CHROMIUM_MIN_SESSION_SECONDS:
                print(
                    f"Chromium exited with code {last_exit_code} after "
                    f"{elapsed:.0f}s — treating it as the end of the session."
                )
                return 0
            if index == 0:
                print(
                    "Chromium app mode failed with "
                    f"{label} (exit code {last_exit_code}); retrying with default profile."
                )
                continue

        return last_exit_code
    except KeyboardInterrupt:
        return 0
    finally:
        if chromium_process and chromium_process.poll() is None:
            chromium_process.terminate()
            try:
                chromium_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                chromium_process.kill()
        if backend_process and backend_process.poll() is None:
            backend_process.terminate()
            try:
                backend_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                backend_process.kill()

def check_linux_webview_deps() -> tuple[bool, str]:
    if sys.platform != "linux":
        return True, ""
    try:
        import gi
        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk
        gi.require_version("WebKit2", "4.1")
        from gi.repository import WebKit2
        return True, ""
    except ImportError as e:
        return False, f"Missing GI bindings: {e}"
    except ValueError as e:
        return False, f"Missing GTK/WebKit: {e}"

def _ensure_windows_icon() -> bool:
    if WINDOWS_ICON_PATH.exists():
        return True
    try:
        from PIL import Image
        img = Image.open(APP_ICON_PATH)
        WINDOWS_ICON_PATH.parent.mkdir(parents=True, exist_ok=True)
        img.save(
            WINDOWS_ICON_PATH,
            format="ICO",
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
        )
        return True
    except Exception as exc:
        print(f"Could not generate Windows icon: {exc}")
        return False

def _windows_set_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
    except Exception as exc:
        print(f"Could not set AppUserModelID: {exc}")

def _macos_set_app_metadata() -> None:
    if sys.platform != "darwin":
        return
    try:
        from Foundation import NSBundle, NSProcessInfo
        try:
            NSProcessInfo.processInfo().setProcessName_("Fragmenta")
        except Exception:
            pass
        bundle = NSBundle.mainBundle()
        info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
        if info is not None:
            info["CFBundleName"] = "Fragmenta"
            info["CFBundleDisplayName"] = "Fragmenta"
    except Exception as exc:
        print(f"Could not set macOS app name: {exc}")


def _macos_set_webview_app_name() -> None:
    if sys.platform != "darwin":
        return
    try:
        from webview.platforms import cocoa as _cocoa
        if getattr(_cocoa, "info", None) is not None:
            _cocoa.info["CFBundleName"] = "Fragmenta"
            _cocoa.info["CFBundleDisplayName"] = "Fragmenta"
            _cocoa.info["CFBundleShortVersionString"] = ABOUT_VERSION
            _cocoa.info["NSHumanReadableCopyright"] = ABOUT_COPYRIGHT
            try:
                from AppKit import NSAttributedString
                _cocoa.info["Credits"] = NSAttributedString.alloc().initWithString_(
                    ABOUT_CREDITS
                )
            except Exception:
                pass
    except Exception as exc:
        print(f"Could not set webview app name: {exc}")


def _macos_apply_dock_icon() -> None:
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSImage
        image = NSImage.alloc().initByReferencingFile_(str(APP_ICON_PATH))
        if image is not None:
            NSApplication.sharedApplication().setApplicationIconImage_(image)
    except Exception as exc:
        print(f"Could not set macOS dock icon: {exc}")


def _linux_set_app_metadata() -> None:
    if sys.platform != "linux":
        return
    if not APP_ICON_PATH.exists():
        return
    try:
        import gi
        gi.require_version("Gtk", "3.0")
        from gi.repository import GLib, Gtk
        GLib.set_prgname(APP_WM_CLASS)
        GLib.set_application_name("Fragmenta")
        try:
            gi.require_version("Gdk", "3.0")
            from gi.repository import Gdk
            Gdk.set_program_class(APP_WM_CLASS)
        except Exception:
            pass
        Gtk.Window.set_default_icon_from_file(str(APP_ICON_PATH))
    except Exception as exc:
        print(f"Could not set Linux app metadata: {exc}")


def _linux_apply_window_icon() -> None:
    if sys.platform != "linux":
        return
    if not APP_ICON_PATH.exists():
        return
    try:
        from webview.platforms.gtk import BrowserView
        for inst in BrowserView.instances.values():
            gtk_window = getattr(inst, "window", None)
            if gtk_window is None:
                continue
            try:
                gtk_window.set_icon_from_file(str(APP_ICON_PATH))
            except Exception:
                pass
    except Exception as exc:
        print(f"Could not set Linux window icon: {exc}")


def _windows_apply_window_icon() -> None:
    if sys.platform != "win32":
        return
    if not _ensure_windows_icon():
        return
    try:
        import ctypes
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x00000010

        hwnd = ctypes.windll.user32.FindWindowW(None, WINDOWS_WINDOW_TITLE)
        if not hwnd:
            return
        icon_path = str(WINDOWS_ICON_PATH)
        h_small = ctypes.windll.user32.LoadImageW(
            None, icon_path, IMAGE_ICON, 16, 16, LR_LOADFROMFILE
        )
        h_big = ctypes.windll.user32.LoadImageW(
            None, icon_path, IMAGE_ICON, 32, 32, LR_LOADFROMFILE
        )
        if h_small:
            ctypes.windll.user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
        if h_big:
            ctypes.windll.user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
    except Exception as exc:
        print(f"Could not set Windows window icon: {exc}")


def bring_over_window_storage(source: Path, target: Path) -> None:
    """The installed app's first launch starts from the window storage of a
    source install on this computer, so its Performance channels, presets and
    MIDI mappings come along; the page then moves them into the data folder.
    Only while the app has no storage of its own, so none of it is replaced.
    Not on a Mac: WKWebView keeps each app's storage itself and ignores the
    folder we name."""
    if (os.environ.get("FRAGMENTA_PACKAGED") != "1" or sys.platform == "darwin"
            or target.exists() or not source.is_dir()):
        return
    try:
        # Caches rebuild themselves; Singleton* and lockfile are the old
        # window's locks.
        shutil.copytree(source, target, symlinks=True,
                        ignore=shutil.ignore_patterns("*Cache*", "Crashpad", "Singleton*", "lockfile"))
        print(f"Brought over the window storage of {source}.")
    except shutil.Error:
        print(f"Brought over the window storage of {source}, except files it still had open.")
    except OSError as exc:
        print(f"Could not bring over the window storage of {source}: {exc}")
        shutil.rmtree(target, ignore_errors=True)


def _chromium_show_output_devices(profile_dir: Path, origin: str) -> None:
    """Let Settings > Audio list the output devices in Chromium app mode.

    Same cause as on Windows (below): Chromium lists output devices only to
    pages with microphone permission, so the app's own profile showed the
    system device alone. Write the permission for the app's page into the
    profile's Preferences before Chromium starts (it rewrites the file while
    running). No prompt appears, and the microphone is never opened: the page
    doesn't call getUserMedia. A file that won't parse is left alone.
    """
    prefs_path = profile_dir / "Default" / "Preferences"
    try:
        prefs = json.loads(prefs_path.read_text(encoding="utf-8")) if prefs_path.exists() else {}
    except (OSError, ValueError):
        return
    if not isinstance(prefs, dict):
        return
    try:
        mic = (prefs.setdefault("profile", {})
                    .setdefault("content_settings", {})
                    .setdefault("exceptions", {})
                    .setdefault("media_stream_mic", {}))
        entry = mic.setdefault(f"{origin},*", {})
        if entry.get("setting") == 1:
            return
        entry["setting"] = 1
        prefs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = prefs_path.with_name("Preferences.fragmenta-tmp")
        tmp.write_text(json.dumps(prefs), encoding="utf-8")
        os.replace(tmp, prefs_path)
    except (AttributeError, OSError) as exc:
        print(f"Could not let the window list output devices: {exc}")


def _windows_show_output_devices(window) -> None:
    """Let Settings > Audio list the output devices on Windows.

    WebView2, like Chromium, lists output devices only to pages with microphone
    permission; without it the page sees the system device alone. Grant it to
    the app's own page in the window's profile. No prompt appears, and the
    microphone is never opened: the page doesn't call getUserMedia. The grant
    is saved in the profile, so from the next launch it's there before the page
    loads; this time Settings picks the devices up when it opens.
    """
    if sys.platform != "win32":
        return
    try:
        from System import Action
        from Microsoft.Web.WebView2.Core import (
            CoreWebView2PermissionKind,
            CoreWebView2PermissionState,
        )

        form = window.native

        def grant():
            form.browser.webview.CoreWebView2.Profile.SetPermissionStateAsync(
                CoreWebView2PermissionKind.Microphone,
                BACKEND_URL,
                CoreWebView2PermissionState.Allow,
            )

        form.Invoke(Action(grant))
    except Exception as exc:
        print(f"Could not let the window list output devices: {exc}")


DEFAULT_WINDOW_SIZE = (1400, 850)
DEFAULT_MIN_SIZE = (1000, 700)


def ui_scale_for(screen_width: int) -> float:
    """How much to magnify the interface on a display this wide.

    Deliberately decided here rather than in the web app. The page can't be
    trusted to measure its own display: Brave — which is what `find_chromium`
    picks up on plenty of Linux boxes — farbles `window.screen` for
    fingerprinting resistance and reports a flat 1280x800 no matter what
    monitor you're on. The launcher can read the real screen, so it decides.

    `screen_width` is physical pixels, so this must only be called with a size
    from `detect_screen_size` (which already divides out any desktop scaling).
    """
    if screen_width >= 3400:
        return 1.5   # 4K and up, unscaled desktop
    if screen_width >= 2700:
        return 1.3   # 3K / ultrawide
    if screen_width >= 2200:
        return 1.15  # 1440p
    return 1.0       # 1080p and below — already the right size


def desktop_scale() -> float:
    """How much the desktop already magnifies X11/Xwayland apps, or 1.0.

    GNOME on Wayland with fractional scaling (e.g. 125%) gives Xwayland apps a
    doubled screen (a 3840x2160 panel reads as 6144x3456 in xrandr) and sets
    Xft.dpi to 192 so they render at 2x; plain X11 scaling sets Xft.dpi or
    GDK_SCALE. Ignoring that made the launcher mistake a scaled 4K desktop for
    an unscaled 6K one and force a smaller zoom over the desktop's own.
    """
    if sys.platform != "linux":
        return 1.0
    scale = 1.0
    try:
        scale = max(scale, float(os.environ.get("GDK_SCALE", "1")))
    except ValueError:
        pass
    try:
        out = subprocess.run(
            ["xrdb", "-query"], capture_output=True, text=True, timeout=3,
        ).stdout
        match = re.search(r"^Xft\.dpi:\s*([\d.]+)", out, re.M)
        if match:
            scale = max(scale, float(match.group(1)) / 96.0)
    except Exception:
        pass
    return scale


def detect_screen_size() -> tuple[int, int] | None:
    """Best-effort screen size in logical pixels, or None if it can't be read.

    Deliberately avoids importing pywebview: the Chromium launch path is the
    default on Linux and shouldn't pay for a GTK initialisation just to ask
    how big the display is.
    """
    if sys.platform == "win32":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.SetProcessDPIAware()
            width, height = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
            # Those are physical pixels now that the process is DPI-aware, but
            # pywebview takes logical sizes and scales them by the DPI itself
            # (WinForms AutoScaleMode.Dpi) — on a 125-150% display the window
            # came out that much too big. Convert back with the system DPI.
            try:
                dpi = user32.GetDpiForSystem()
            except AttributeError:  # before Windows 10 1607
                hdc = user32.GetDC(0)
                dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
                user32.ReleaseDC(0, hdc)
            if dpi and dpi > 96:
                width, height = int(width * 96 / dpi), int(height * 96 / dpi)
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass

    if sys.platform == "linux":
        # Works under X11 and XWayland. "current WxH" is the composed desktop
        # size across all outputs, so it also covers multi-monitor setups.
        try:
            out = subprocess.run(
                ["xrandr", "--current"], capture_output=True, text=True, timeout=3,
            ).stdout
            match = re.search(r"current\s+(\d+)\s*x\s*(\d+)", out)
            if match:
                width, height = int(match.group(1)), int(match.group(2))
                # xrandr reports X pixels; if the desktop is running scaled,
                # the toolkit's logical space is smaller by that factor.
                factor = desktop_scale()
                if factor > 1:
                    width, height = int(width / factor), int(height / factor)
                if width > 0 and height > 0:
                    return width, height
        except Exception:
            pass

    if sys.platform == "darwin":
        # Points, not pixels. system_profiler's "Resolution" is the panel's
        # physical size (3024x1964 on a 14" MacBook Pro, which works at
        # 1512x982), so the window was asked for at about twice the screen.
        # visibleFrame also leaves out the menu bar and Dock.
        try:
            from AppKit import NSScreen
            frame = NSScreen.mainScreen().visibleFrame()
            width, height = int(frame.size.width), int(frame.size.height)
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["system_profiler", "SPDisplaysDataType"],
                capture_output=True, text=True, timeout=6,
            ).stdout
            match = re.search(r"UI Looks like:\s+(\d+)\s*x\s*(\d+)", out)
            if match:
                return int(match.group(1)), int(match.group(2))
        except Exception:
            pass

    # Portable last resort. Tk isn't always installed, hence the guard.
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        width, height = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass

    return None


def _window_geometry(screen: tuple[int, int] | None) -> tuple[int, int, int, int]:
    """Size the window from the display instead of a baked-in 1400x850.

    A fixed size that looks generous on a 1080p laptop covers about a third
    of a 4K panel. Open at a share of the screen instead, clamped so it stays
    sane on both very small and very large displays.

    Returns (width, height, min_width, min_height), falling back to the old
    fixed size when the screen can't be read.
    """
    default_w, default_h = DEFAULT_WINDOW_SIZE
    min_w, min_h = DEFAULT_MIN_SIZE
    if not screen:
        return default_w, default_h, min_w, min_h
    sw, sh = int(screen[0]), int(screen[1])
    if sw <= 0 or sh <= 0:
        return default_w, default_h, min_w, min_h

    # The UI is laid out for a 1650x960 viewport and zooms itself to fit
    # whatever window it gets (index.html), so the window only needs the
    # right shape: that design size plus a title bar, scaled down evenly
    # when it doesn't fit in 92% of the screen. Same composition everywhere.
    design_w, design_h = 1650, 952
    fit = min(1.0, sw * 0.92 / design_w, sh * 0.92 / design_h)
    width, height = int(design_w * fit), int(design_h * fit)

    # Never demand a minimum the screen can't satisfy, or the window manager
    # gets a window that won't fit on the display.
    min_w = min(min_w, max(640, sw - 80))
    min_h = min(min_h, max(480, sh - 80))

    return width, height, min_w, min_h


def run_pywebview_mode() -> int:
    _macos_set_app_metadata()
    try:
        import webview
    except ImportError:
        print("pywebview is unavailable; falling back to browser mode.")
        return run_browser_mode()

    _macos_set_webview_app_name()
    _windows_set_app_id()
    _linux_set_app_metadata()

    if sys.platform == "linux":
        deps_ok, deps_error = check_linux_webview_deps()
        if not deps_ok:
            print("=" * 60)
            print("DESKTOP MODE UNAVAILABLE")
            print("=" * 60)
            print(f"Reason: {deps_error}")
            print()
            print("To use the desktop window, install system dependencies:")
            print()
            print("  Ubuntu/Debian:")
            print("    sudo apt install python3-gi python3-gi-cairo gir1.2-webkit2-4.1")
            print()
            print("  Fedora:")
            print("    sudo dnf install python3-gobject webkit2gtk4.1")
            print()
            print("  Arch:")
            print("    sudo pacman -S python-gobject webkit2gtk")
            print()
            print("Falling back to browser mode...")
            print("=" * 60)
            return run_browser_mode()

    backend_process = None
    try:
        if not backend_process_running():
            backend_process = start_backend_subprocess(watch_parent=True)
            if not wait_for_backend():
                print("Backend failed to start in time.")
                return 1
        announce_ui_ready()

        try:
            win_w, win_h, min_w, min_h = _window_geometry(detect_screen_size())
            window = webview.create_window(
                title=WINDOWS_WINDOW_TITLE,
                url=BACKEND_URL,
                width=win_w,
                height=win_h,
                min_size=(min_w, min_h),
                background_color="#F2EDE1",  # Linen's background, shown until the page paints
            )
            if sys.platform == "win32":
                window.events.shown += _windows_apply_window_icon
                window.events.loaded += _windows_show_output_devices
            elif sys.platform == "linux":
                window.events.shown += _linux_apply_window_icon
            elif sys.platform == "darwin":
                window.events.shown += _macos_apply_dock_icon
            if backend_process is not None:
                _close_on_uninstall(backend_process, window.destroy)

            bring_over_window_storage(SOURCE_WEBVIEW_STORAGE_DIR, WEBVIEW_STORAGE_DIR)
            WEBVIEW_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
            start_kwargs = {"private_mode": False, "storage_path": str(WEBVIEW_STORAGE_DIR)}
            # pywebview 6's Windows backend builds the form icon from `icon`
            # (its docstring still says GTK/QT only); without it the form takes
            # python.exe's icon, which is what the taskbar showed. Up to 5.0
            # start() has no `icon` parameter at all, hence the check.
            if (sys.platform == "win32" and _ensure_windows_icon()
                    and "icon" in inspect.signature(webview.start).parameters):
                start_kwargs["icon"] = str(WINDOWS_ICON_PATH)
            webview.start(**start_kwargs)
            return 0 if window else 1
        except Exception as exc:
            print(
                "pywebview initialization failed "
                f"({exc}); falling back to browser mode."
            )
            print(
                "Tip: ensure required GTK/WebKit system packages are installed."
            )
            return run_browser_mode()
    finally:
        if backend_process and backend_process.poll() is None:
            backend_process.terminate()
            try:
                backend_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                backend_process.kill()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Fragmenta desktop app")
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Use the system browser instead of the pywebview window",
    )
    parser.add_argument(
        "--chromium",
        action="store_true",
        help=(
            "Launch in a real Chromium browser (--app mode) instead of the "
            "native window. Only needed for cue output-device routing "
            "(AudioContext.setSinkId), which the OS WebViews lack on mac/linux."
        ),
    )
    return parser.parse_args()

def _warn_if_environment_stale() -> None:
    """Starting this file directly skips the installer, so after an update it
    can run on an old Python or old packages with nothing saying so."""
    if os.environ.get("FRAGMENTA_PACKAGED") == "1":
        return
    try:
        import install
        wrong_python = sys.version_info[:2] != install.REQUIRED_PY
        stale = wrong_python or not install.deps_up_to_date(install.platform_lock())
    except Exception:
        return  # a broken check shouldn't stop the app from starting
    if not stale:
        return
    launcher = {"win32": "fragmenta.bat", "darwin": "fragmenta.command"}.get(sys.platform, "fragmenta.sh")
    found = "Python %d.%d" % sys.version_info[:2]
    problem = (f"Fragmenta needs Python {install.REQUIRED_PY_STR}, but this is {found}."
               if wrong_python else "The installed packages don't match this version of Fragmenta.")
    print(f"WARNING: {problem} Start it with {launcher} to update them.", file=sys.stderr, flush=True)


def main() -> int:
    args = parse_args()
    _warn_if_environment_stale()
    _install_sigterm_handler()
    configure_backend_endpoint()
    if args.browser:
        return run_browser_mode()
    prefer_chromium = args.chromium or sys.platform == "linux"
    if prefer_chromium:
        chromium_path = find_chromium()
        if chromium_path:
            chromium_exit_code = run_chromium_app_mode(chromium_path)
            if chromium_exit_code == 0:
                return 0
            print(
                "Chromium app mode failed "
                f"(exit code {chromium_exit_code}); falling back to pywebview."
            )
    return run_pywebview_mode()

if __name__ == "__main__":
    raise SystemExit(main())
