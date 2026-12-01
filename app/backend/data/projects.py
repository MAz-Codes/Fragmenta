"""On-disk projects + buffered in-memory editing for SA3 sidecar datasets.

A *project* is a folder under `<user_data_dir>/projects/<name>/` (or wherever
`FRAGMENTA_PROJECTS_DIR` points) holding audio + `.txt` sidecar pairs plus a
hidden `.project.json` with Fragmenta metadata. The on-disk folder is the
**committed** dataset — what training reads, what survives across app
restarts.

The UI works against an **in-memory session** per loaded project. Prompt
edits, auto-annotate output, and just-ingested audio all live in memory
until the user explicitly persists them via:

  Save    → write `.draft.json` (transient, hidden). Survives app restart
            but is not the SA3 deliverable.
  Commit  → flush prompts to `.txt` sidecars, mark current audio as
            committed in `.project.json`, delete `.draft.json`.
  Discard → drop the in-memory session, delete `.draft.json`, remove any
            audio files added since the last commit.

See DATASET_PREP_REDESIGN.md for the full design and rationale.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.backend.data.auto_annotator import AUDIO_EXTENSIONS, _iter_audio_files

logger = logging.getLogger(__name__)

PROJECT_METADATA_FILENAME = ".project.json"
PROJECT_DRAFT_FILENAME = ".draft.json"
DEFAULT_INGEST_MODE = "copy"  # copy | symlink
# How many bulk prompt injections stay undoable per session.
MAX_INJECT_UNDO = 20
INGEST_MODES = ("copy", "symlink")

# SA3's prompting guide (vendor/stable-audio-3/docs/guides/prompting.md)
# distinguishes three generation modes — music, stems / solo instruments,
# and audio samples / SFX — each with its own AudioSparx-tag convention.
# We ship one preset per mode and let the user pick a single id; the rest
# is opinionated defaults. Each segment is rendered by apply_template's
# segment-drop semantics, so missing CLAP attributes never leave dangling
# punctuation.
PROMPT_TEMPLATE_PRESETS: Dict[str, Dict[str, str]] = {
    "music": {
        "label": "Music",
        "description": "Full tracks (SA3's `TrackType: Music` convention).",
        "template": (
            "TrackType: Music, VocalType: {vocal_type}, "
            "Genre: {genre}, Mood: {mood}, Instruments: {instruments}, "
            "BPM: {bpm}, Key: {key}"
        ),
    },
    "instrument": {
        "label": "Instrument / Stem",
        "description": "Isolated parts or single-instrument pieces (`TrackType: Instrument`).",
        "template": (
            "TrackType: Instrument, "
            "Instruments: {instruments}, Genre: {genre}, "
            "BPM: {bpm}, Key: {key}, Mood: {mood}"
        ),
    },
    "sfx": {
        "label": "Sample / SFX",
        "description": "Sound effects, one-shots, samples (`TrackType: SFX`).",
        "template": "TrackType: SFX, {brightness}, {character}",
    },
}
DEFAULT_PROMPT_TEMPLATE_PRESET = "music"

# Names must look like reasonable filesystem folders.
_VALID_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _\-.]{0,99}$")


# ---------- Locations -------------------------------------------------------


def get_projects_dir() -> Path:
    """Resolve the projects root.

    Honors `FRAGMENTA_PROJECTS_DIR` for power users; otherwise sits next to
    `data/` and `models/` under the configured user_data_dir.
    """
    override = os.environ.get("FRAGMENTA_PROJECTS_DIR")
    if override:
        root = Path(override).expanduser()
    else:
        from app.core.config import get_config
        root = get_config().user_data_dir / "projects"
    root.mkdir(parents=True, exist_ok=True)
    return root


def is_safe_project_name(name: Any) -> bool:
    """A plain folder name under the projects root: not empty, not `.` or
    `..`, no path separators. Routes take `<name>` straight from the URL, and
    `.` would resolve to the projects root itself, so a delete would take
    every project with it."""
    if not isinstance(name, str) or not name.strip():
        return False
    if name in (".", "..") or "\x00" in name:
        return False
    if "/" in name or "\\" in name:
        return False
    return Path(name).name == name


def project_path(name: str) -> Path:
    if not is_safe_project_name(name):
        raise ValueError(f"Invalid project name: {name!r}")
    return get_projects_dir() / name


def project_metadata_path(name: str) -> Path:
    return project_path(name) / PROJECT_METADATA_FILENAME


def project_draft_path(name: str) -> Path:
    return project_path(name) / PROJECT_DRAFT_FILENAME


# ---------- Validation ------------------------------------------------------


def _safe_clip_path(proj_path: Path, file_name: str) -> Path:
    """Resolve `proj_path / file_name`, guaranteeing it stays inside the project.

    Clip routes take `<path:file_name>`, which permits slashes and `..`. Without
    this guard a request like `..%2f..%2f..%2ftmp%2ftarget.wav` would resolve to
    an arbitrary location and any destructive op (unlink) would follow it out of
    the project tree. `relative_to` raises ValueError when the resolved path
    escapes — callers translate that into a 4xx.

    Only the *parent* is resolved: ingested clips are often symlinks into a
    source dataset, and resolving the leaf would follow the link and report the
    dataset path as an escape. Leaving the leaf un-followed also keeps unlink()
    acting on the project-local entry rather than the source file.
    """
    if not isinstance(file_name, str) or not file_name:
        raise ValueError("Invalid clip file name.")
    base = proj_path.resolve()
    candidate = proj_path / file_name
    leaf = candidate.name
    if leaf in ("", ".", ".."):
        raise ValueError("Invalid clip file name.")
    parent = candidate.parent.resolve()
    parent.relative_to(base)  # raises ValueError on escape
    return parent / leaf


def sanitize_project_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("Project name must be a string.")
    name = raw.strip()
    if not name:
        raise ValueError("Project name cannot be empty.")
    if name in (".", ".."):
        raise ValueError("Invalid project name.")
    if not _VALID_NAME_RE.match(name):
        raise ValueError(
            "Project name must start with a letter or digit and may only "
            "contain letters, digits, spaces, dashes, underscores, and dots."
        )
    return name


# ---------- Disk persistence: committed state -------------------------------


def _default_metadata(name: str) -> Dict[str, Any]:
    now = time.time()
    return {
        "name": name,
        "created_at": now,
        "modified_at": now,
        "committed_at": None,
        "ingest_mode": DEFAULT_INGEST_MODE,
        "prompt_template_preset": DEFAULT_PROMPT_TEMPLATE_PRESET,
        "source_folders": [],
        "committed_files": [],  # files written to disk + already committed
    }


def _read_metadata(name: str) -> Dict[str, Any]:
    path = project_metadata_path(name)
    if not path.exists():
        return _default_metadata(name)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read project metadata %s: %s; using defaults.", path, exc)
        return _default_metadata(name)
    defaults = _default_metadata(name)
    for k, v in defaults.items():
        data.setdefault(k, v)
    return data


def _write_metadata(name: str, metadata: Dict[str, Any]) -> None:
    metadata["modified_at"] = time.time()
    path = project_metadata_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    os.replace(tmp, path)


def _sidecar_for(audio_path: Path) -> Path:
    return audio_path.with_suffix(".txt")


def _read_sidecar(audio_path: Path) -> str:
    txt = _sidecar_for(audio_path)
    if not txt.exists():
        return ""
    try:
        return txt.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _write_sidecar(audio_path: Path, prompt: str) -> None:
    _sidecar_for(audio_path).write_text(prompt or "", encoding="utf-8")


# ---------- Disk persistence: draft state -----------------------------------


def _read_draft(name: str) -> Optional[Dict[str, Any]]:
    path = project_draft_path(name)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read draft %s: %s; treating as no draft.", path, exc)
        return None


def _write_draft(name: str, draft: Dict[str, Any]) -> None:
    draft["saved_at"] = time.time()
    path = project_draft_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(draft, f, indent=2)
    os.replace(tmp, path)


def _delete_draft(name: str) -> None:
    path = project_draft_path(name)
    if path.exists():
        path.unlink()


# ---------- In-memory session ----------------------------------------------


@dataclass
class ClipState:
    """One clip in an active project session.

    `prompt` is the live in-memory value (what the UI shows). `committed_prompt`
    is what's on disk in the sidecar — used to compute dirtiness.

    `parent` is the original clip's file_name if this clip was produced by a
    slice operation in the current session. In-memory only; not persisted
    across restart (yet). Future merge-back will need disk-level lineage.
    """
    file_name: str
    path: str
    prompt: str = ""
    committed_prompt: str = ""
    committed: bool = True   # False if audio was added since last commit
    parent: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_name": self.file_name,
            "path": self.path,
            "prompt": self.prompt,
            "committed_prompt": self.committed_prompt,
            "committed": self.committed,
            "dirty": self.prompt != self.committed_prompt,
            "parent": self.parent,
        }


@dataclass
class ProjectSession:
    """In-memory view of a project. One per loaded project name.

    Loading happens lazily on first GET. The session stays alive until
    the user discards, commits, or the process exits.
    """
    name: str
    clips: Dict[str, ClipState] = field(default_factory=dict)  # by file_name
    saved_at: Optional[float] = None        # last time .draft.json was written
    last_save_snapshot: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # file_name -> (peaks, duration). Lazily filled by get_or_compute_peaks.
    # Cleared on Discard. Survives an annotate; safe to recompute on miss.
    peaks_cache: Dict[str, Tuple[List[float], float]] = field(default_factory=dict)
    # file_name -> duration_sec. Same lifecycle, but populated cheaply via
    # soundfile.info() instead of waiting for a peaks fetch.
    duration_cache: Dict[str, float] = field(default_factory=dict)
    # Undo stack for bulk prompt injection. Newest last; each entry is
    # {file_name: (before, after)}. Bounded — an injection can carry a few
    # hundred clips, and an unbounded history of them is a slow leak.
    # Session-scoped by design: it dies with the session on discard/reload,
    # which is exactly when "undo the last inject" stops making sense.
    inject_undo: List[Dict[str, Tuple[str, str]]] = field(default_factory=list)

    def _draft_snapshot(self) -> Dict[str, str]:
        """Map file_name -> prompt, only for clips whose prompt differs from
        the committed sidecar. Used both to decide if a Save is needed and
        to compute the on-disk draft contents."""
        return {c.file_name: c.prompt for c in self.clips.values() if c.prompt != c.committed_prompt}

    def has_dirty_prompts(self) -> bool:
        return any(c.prompt != c.committed_prompt for c in self.clips.values())

    def has_uncommitted_files(self) -> bool:
        return any(not c.committed for c in self.clips.values())

    def has_unsaved_changes(self) -> bool:
        """True if the in-memory state differs from the saved draft."""
        return self._draft_snapshot() != self.last_save_snapshot

    def to_dict(self) -> Dict[str, Any]:
        ordered = sorted(self.clips.values(), key=lambda c: c.file_name)
        # Phase 6 — pre-encoded latents state. The latents live inside the
        # project at .latents/. Surface presence + count for the UI, plus
        # the per-project "don't ask again" flag for the post-commit dialog.
        proj_path = project_path(self.name)
        latents_dir = proj_path / ".latents"
        latents_npy = (
            [p for p in latents_dir.glob("*.npy") if p.name != "silence.npy"]
            if latents_dir.exists() else []
        )
        # _meta.json is written only when a run completes; without it the
        # files are a cancelled or failed run's leftovers and don't count.
        latents_ae = None
        try:
            latents_ae = json.loads(
                (latents_dir / "_meta.json").read_text(encoding="utf-8")
            ).get("autoencoder")
        except (OSError, ValueError, AttributeError):
            pass
        return {
            "name": self.name,
            "created_at": self.metadata.get("created_at"),
            "modified_at": self.metadata.get("modified_at"),
            "committed_at": self.metadata.get("committed_at"),
            "ingest_mode": self.metadata.get("ingest_mode", DEFAULT_INGEST_MODE),
            "prompt_template_preset": (
                self.metadata.get("prompt_template_preset") or DEFAULT_PROMPT_TEMPLATE_PRESET
            ),
            "prompt_template_presets": [
                {"id": k, "label": v["label"], "description": v["description"], "template": v["template"]}
                for k, v in PROMPT_TEMPLATE_PRESETS.items()
            ],
            "source_folders": list(self.metadata.get("source_folders", [])),
            "saved_at": self.saved_at,
            "dirty": self.has_dirty_prompts() or self.has_uncommitted_files(),
            "has_unsaved_changes": self.has_unsaved_changes(),
            "uncommitted_files": [c.file_name for c in ordered if not c.committed],
            "clips": [c.to_dict() for c in ordered],
            "clip_count": len(self.clips),
            # How many bulk injections can still be undone. Drives the Undo
            # button's enabled state, and survives a page refresh because it
            # rides along with every project fetch.
            "inject_undo_depth": len(self.inject_undo),
            "latents_present": bool(latents_npy) and latents_ae is not None,
            "latents_count": len(latents_npy),
            # same-s (small models) or same-l (medium) — the UI only offers
            # the cache as ready when it matches the chosen base.
            "latents_autoencoder": latents_ae,
        }


# Registry of active sessions keyed by project name.
_sessions: Dict[str, ProjectSession] = {}
_sessions_lock = threading.Lock()


def _get_or_load_session(name: str) -> ProjectSession:
    """Return the active session for `name`, loading from disk if needed."""
    with _sessions_lock:
        existing = _sessions.get(name)
        if existing is not None:
            return existing

    # Validate folder exists.
    path = project_path(name)
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Project not found: {name}")

    metadata = _read_metadata(name)
    committed_files = set(metadata.get("committed_files") or [])

    # Build clip states from the disk layout. `committed_prompt` is whatever's
    # in the .txt sidecar today.
    clips: Dict[str, ClipState] = {}
    for audio_path in sorted(path.iterdir()):
        if not audio_path.is_file():
            continue
        if audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        committed_prompt = _read_sidecar(audio_path)
        is_committed = audio_path.name in committed_files
        clips[audio_path.name] = ClipState(
            file_name=audio_path.name,
            path=str(audio_path),
            prompt=committed_prompt,
            committed_prompt=committed_prompt,
            committed=is_committed,
        )

    session = ProjectSession(name=name, clips=clips, metadata=metadata)

    # Overlay any draft prompts on top of committed values.
    draft = _read_draft(name)
    if draft:
        for file_name, prompt in (draft.get("prompts") or {}).items():
            clip = session.clips.get(file_name)
            if clip is not None:
                clip.prompt = prompt
        session.saved_at = draft.get("saved_at")
        session.last_save_snapshot = dict(draft.get("prompts") or {})

    with _sessions_lock:
        # Race: another thread may have loaded concurrently. Use whichever
        # got in first.
        existing = _sessions.get(name)
        if existing is not None:
            return existing
        _sessions[name] = session
        return session


def _drop_session(name: str) -> None:
    with _sessions_lock:
        _sessions.pop(name, None)


# ---------- CRUD ------------------------------------------------------------


def list_projects() -> List[Dict[str, Any]]:
    root = get_projects_dir()
    out: List[Dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            meta = _read_metadata(entry.name)
        except Exception as exc:
            logger.warning("Skipping project %s: %s", entry.name, exc)
            continue
        clip_count = sum(
            1 for f in entry.iterdir()
            if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS
        )
        has_draft = project_draft_path(entry.name).exists()
        out.append({
            "name": entry.name,
            "created_at": meta.get("created_at"),
            "modified_at": meta.get("modified_at"),
            "committed_at": meta.get("committed_at"),
            "clip_count": clip_count,
            "has_draft": has_draft,
        })
    return out


def create_project(name: str) -> Dict[str, Any]:
    name = sanitize_project_name(name)
    path = project_path(name)
    if path.exists():
        raise FileExistsError(f"Project '{name}' already exists.")
    path.mkdir(parents=True)
    metadata = _default_metadata(name)
    _write_metadata(name, metadata)
    return get_project(name)


def get_project(name: str) -> Dict[str, Any]:
    session = _get_or_load_session(name)
    with session.lock:
        return session.to_dict()


def _stage_file(src: Path, dst: Path, mode: str) -> str:
    """Place `src` at `dst` using the requested ingest mode."""
    if dst.exists() or dst.is_symlink():
        return "skipped"
    if mode == "symlink":
        try:
            dst.symlink_to(src.resolve())
            return "symlinked"
        except OSError as exc:
            logger.warning("Symlink failed for %s -> %s: %s; falling back to copy.", src, dst, exc)
            shutil.copy2(src, dst)
            return "copied"
    else:
        shutil.copy2(src, dst)
        return "copied"


def _read_source_annotation(audio_path: Path) -> str:
    """Text of `<audio name>.txt` beside a file being added, or ''."""
    sidecar = audio_path.with_suffix(".txt")
    try:
        if not sidecar.is_file() or sidecar.stat().st_size > 64 * 1024:
            return ""
        return " ".join(sidecar.read_text(encoding="utf-8", errors="replace").split())
    except OSError:
        return ""


def ingest_folder(name: str, source_folder: Path, mode: str) -> Dict[str, Any]:
    """Add every audio file under `source_folder` to project `name`.

    Audio is written to disk immediately (we don't buffer gigabytes). The
    new files are flagged as uncommitted in the session so a later Discard
    can remove them.
    """
    if mode not in INGEST_MODES:
        raise ValueError(f"Invalid ingest mode: {mode}")
    # Defence in depth: containerised deploys must never create symlinks that
    # could alias arbitrary host files into the readable project tree. The route
    # already blocks this in headless mode; downgrade here too for any caller.
    if mode == "symlink" and os.environ.get("FRAGMENTA_DOCKER") == "1":
        logger.warning("Symlink ingest requested under FRAGMENTA_DOCKER; forcing copy mode.")
        mode = "copy"
    if not source_folder.exists() or not source_folder.is_dir():
        raise FileNotFoundError(f"Source folder not found: {source_folder}")

    session = _get_or_load_session(name)
    proj_path = project_path(name)

    files = _iter_audio_files(source_folder)
    if not files:
        raise ValueError(f"No audio files found in {source_folder}")

    copied = 0
    symlinked = 0
    skipped = 0
    annotated = 0
    with session.lock:
        for src in files:
            dst = proj_path / src.name
            tag = _stage_file(src, dst, mode)
            if tag == "copied":
                copied += 1
            elif tag == "symlinked":
                symlinked += 1
            else:
                skipped += 1
            if tag != "skipped" and src.name not in session.clips:
                # Newly added file — uncommitted. A .txt with the same name
                # beside the source is its annotation (the layout Fragmenta
                # and Stable Audio's own tools write); it comes in as an
                # unsaved edit, like any other.
                prompt = _read_source_annotation(src)
                annotated += 1 if prompt else 0
                session.clips[src.name] = ClipState(
                    file_name=src.name,
                    path=str(dst),
                    prompt=prompt,
                    committed_prompt="",
                    committed=False,
                )

        session.metadata["ingest_mode"] = mode
        src_abs = str(source_folder.resolve())
        if src_abs not in session.metadata.setdefault("source_folders", []):
            session.metadata["source_folders"].append(src_abs)

    return {
        "copied": copied,
        "symlinked": symlinked,
        "skipped": skipped,
        "added": copied + symlinked,
        "annotated": annotated,
    }


def update_clip_prompt(name: str, file_name: str, prompt: str) -> Dict[str, Any]:
    """In-memory only. Disk is not touched until Save or Commit."""
    session = _get_or_load_session(name)
    with session.lock:
        clip = session.clips.get(file_name)
        if clip is None:
            raise FileNotFoundError(f"Clip not found in project '{name}': {file_name}")
        clip.prompt = prompt or ""
        return clip.to_dict()


def inject_clip_prompts(
    name: str,
    text: str,
    file_names: Optional[List[str]] = None,
    mode: str = "append",
    separator: str = ", ",
) -> Dict[str, Any]:
    """Splice `text` into many clip prompts at once. In-memory, like
    update_clip_prompt — disk is untouched until Save or Commit.

    `file_names=None` targets every clip in the project. `mode` is one of
    append / prepend / replace; append and prepend only insert `separator`
    when there's an existing prompt to separate from, so injecting into a
    blank field yields the bare text rather than a leading comma.

    Unknown file names are reported back in `missing` rather than raising:
    a stale selection in the UI shouldn't fail the whole batch.
    """
    if mode not in ("append", "prepend", "replace"):
        raise ValueError(f"Unknown inject mode: {mode}")

    text = (text or "").strip()
    if not text:
        raise ValueError("text is required")

    session = _get_or_load_session(name)
    with session.lock:
        if file_names is None:
            targets = list(session.clips.keys())
            missing: List[str] = []
        else:
            targets = [f for f in file_names if f in session.clips]
            missing = [f for f in file_names if f not in session.clips]

        # before/after per clip, so undo can tell "still as I left it" from
        # "the user has since edited this by hand" and skip the latter.
        snapshot: Dict[str, Tuple[str, str]] = {}
        for file_name in targets:
            clip = session.clips[file_name]
            before = clip.prompt or ""
            existing = before.strip()
            if mode == "replace" or not existing:
                clip.prompt = text
            elif mode == "append":
                clip.prompt = f"{existing}{separator}{text}"
            else:
                clip.prompt = f"{text}{separator}{existing}"
            snapshot[file_name] = (before, clip.prompt)

        if snapshot:
            session.inject_undo.append(snapshot)
            del session.inject_undo[:-MAX_INJECT_UNDO]

        return {
            "updated": len(snapshot),
            "missing": missing,
            "undo_depth": len(session.inject_undo),
        }


def clip_prompts(name: str) -> Dict[str, str]:
    """{file_name: current in-memory prompt} for every clip."""
    session = _get_or_load_session(name)
    with session.lock:
        return {c.file_name: c.prompt or "" for c in session.clips.values()}


def set_clip_prompts(name: str, prompts: Dict[str, str]) -> Dict[str, Any]:
    """Set many clips' prompts at once, each to its own text (an annotation
    file import). In-memory like every other edit, and one step on the same
    undo stack as a bulk injection, so Undo takes the whole import back."""
    session = _get_or_load_session(name)
    with session.lock:
        snapshot: Dict[str, Tuple[str, str]] = {}
        for file_name, text in prompts.items():
            clip = session.clips.get(file_name)
            if clip is None or (clip.prompt or "") == text:
                continue
            snapshot[file_name] = (clip.prompt or "", text)
            clip.prompt = text
        if snapshot:
            session.inject_undo.append(snapshot)
            del session.inject_undo[:-MAX_INJECT_UNDO]
        return {"updated": len(snapshot), "undo_depth": len(session.inject_undo)}


def undo_inject_prompts(name: str) -> Dict[str, Any]:
    """Roll back the most recent bulk injection.

    Only clips whose prompt still matches what that injection produced are
    restored; anything edited by hand since is left alone and counted in
    `skipped`, so undo can never silently discard newer work.
    """
    session = _get_or_load_session(name)
    with session.lock:
        if not session.inject_undo:
            raise LookupError("Nothing to undo")

        snapshot = session.inject_undo.pop()
        restored = 0
        skipped = 0
        for file_name, (before, after) in snapshot.items():
            clip = session.clips.get(file_name)
            if clip is None:
                # Clip deleted since the injection — nothing to restore.
                skipped += 1
                continue
            if (clip.prompt or "") != after:
                skipped += 1
                continue
            clip.prompt = before
            restored += 1

        return {
            "restored": restored,
            "skipped": skipped,
            "undo_depth": len(session.inject_undo),
        }


def delete_clip(name: str, file_name: str) -> None:
    """Remove a clip immediately (audio + sidecar + session entry).

    Treated like ingest: the disk change happens now, since carrying a
    pending-deletion in memory complicates everything for no real win.
    Discard cannot recover deleted files.
    """
    session = _get_or_load_session(name)
    proj_path = project_path(name)
    with session.lock:
        # Reject path-traversal file names and anything not actually tracked in
        # this project's session before we unlink. `<path:file_name>` allows
        # slashes and `..`, so an unconstrained `proj_path / file_name` could
        # delete files outside the project tree.
        if file_name not in session.clips:
            raise FileNotFoundError(f"Clip not found in project '{name}': {file_name}")
        audio_path = _safe_clip_path(proj_path, file_name)
        txt_path = _sidecar_for(audio_path)
        # `exists()` follows symlinks, so a dangling symlink (source moved or
        # deleted) would be left behind without the is_symlink() check. Either
        # way only the project-local entry is unlinked — never the source.
        if audio_path.exists() or audio_path.is_symlink():
            audio_path.unlink()
        if txt_path.exists():
            txt_path.unlink()
        session.clips.pop(file_name, None)
        # Evict any cached peaks for this file (regardless of N).
        for key in list(session.peaks_cache):
            if key.startswith(f"{file_name}:"):
                del session.peaks_cache[key]
        session.duration_cache.pop(file_name, None)
        committed = session.metadata.get("committed_files") or []
        if file_name in committed:
            session.metadata["committed_files"] = [f for f in committed if f != file_name]
    # Invalidate latents — outside the lock so we don't block under FS I/O.
    _invalidate_latents(name)


# ---------- Save / Commit / Discard -----------------------------------------


def save_project(name: str) -> Dict[str, Any]:
    """Persist the current in-memory prompt diffs as a hidden draft."""
    session = _get_or_load_session(name)
    with session.lock:
        snapshot = session._draft_snapshot()
        draft = {
            "prompts": snapshot,
            "uncommitted_files": [c.file_name for c in session.clips.values() if not c.committed],
        }
        _write_draft(name, draft)
        session.saved_at = time.time()
        session.last_save_snapshot = dict(snapshot)
        return session.to_dict()


def _invalidate_latents(name: str) -> None:
    """Phase 6 — wipe any pre-encoded latents for this project.

    Latents are bound to specific source-clip content; any mutation that
    changes the source set (commit, delete_clip, slice_clip) renders them
    misaligned. v1 strategy is wipe-and-recompute; per-clip invalidation
    is a follow-up (not worth the complexity for the speed-up we get).
    """
    latents_dir = project_path(name) / ".latents"
    if latents_dir.exists():
        shutil.rmtree(latents_dir, ignore_errors=True)


def commit_project(name: str) -> Dict[str, Any]:
    """Flush in-memory state to disk as the canonical SA3 dataset.

    Overwrites existing sidecars. Marks all current audio as committed.
    Deletes any draft. Wipes any pre-encoded latents — re-encode is
    explicit via the post-commit dialog or the Training-tab button.
    """
    _invalidate_latents(name)
    session = _get_or_load_session(name)
    proj_path = project_path(name)
    with session.lock:
        # Write a sidecar for every clip, even if the prompt didn't change.
        # This guarantees the on-disk state is exactly the in-memory state
        # after Commit, no surprises.
        for clip in session.clips.values():
            audio_path = proj_path / clip.file_name
            _write_sidecar(audio_path, clip.prompt)
            clip.committed_prompt = clip.prompt
            clip.committed = True

        session.metadata["committed_files"] = sorted(session.clips.keys())
        session.metadata["committed_at"] = time.time()
        _write_metadata(name, session.metadata)
        _delete_draft(name)
        session.saved_at = None
        session.last_save_snapshot = {}
        return session.to_dict()


def delete_project(name: str) -> None:
    """Permanently remove a project — folder, sidecars, drafts, session.

    Destructive: there is no recovery path. Caller should confirm with
    the user before invoking.
    """
    proj_path = project_path(name)
    if not proj_path.exists():
        raise FileNotFoundError(f"Project not found: {name}")

    # Cancel any in-flight annotate first, drop the session, then nuke
    # the folder. Order matters: if we rm the folder while another
    # thread is writing to it (e.g. annotate writing prompts to memory
    # is fine, but the audio-stream endpoint could be holding a file
    # handle), at least the session is gone so no fresh writes happen.
    with _sessions_lock:
        existing = _sessions.pop(name, None)
    if existing is not None:
        existing.cancel_event.set()
    shutil.rmtree(proj_path, ignore_errors=True)


def discard_project(name: str) -> Dict[str, Any]:
    """Throw away all uncommitted work.

    - Delete the draft.
    - Delete audio files added since the last commit (and their sidecars).
    - Drop the in-memory session so the next GET rebuilds from disk.
    """
    session = _get_or_load_session(name)
    proj_path = project_path(name)
    with session.lock:
        # Cancel any in-flight annotate before we tear state apart.
        session.cancel_event.set()

        uncommitted = [c.file_name for c in session.clips.values() if not c.committed]
        for file_name in uncommitted:
            audio_path = proj_path / file_name
            txt_path = _sidecar_for(audio_path)
            # is_symlink() so dangling symlinks (source moved/deleted) are
            # still cleaned up — exists() follows the link and reports False.
            if audio_path.exists() or audio_path.is_symlink():
                audio_path.unlink()
            if txt_path.exists():
                txt_path.unlink()

        _delete_draft(name)

    _drop_session(name)
    return get_project(name)


# ---------- Annotate cancellation handle ------------------------------------


def get_session_handle(name: str) -> ProjectSession:
    """Used by the annotate endpoint to share a cancel handle + clip dict."""
    return _get_or_load_session(name)


def reset_cancel(session: ProjectSession) -> None:
    session.cancel_event.clear()


# ---------- Prompt template -------------------------------------------------


_TEMPLATE_VAR_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def _render_value(name: str, raw: Any) -> str:
    """Stringify one variable value. Lists get joined; falsy is empty."""
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw if str(x).strip()]
        return ", ".join(parts)
    text = str(raw).strip()
    return text


def apply_template(template: str, attributes: Dict[str, Any]) -> str:
    """Segment-based templating with graceful missing-value handling.

    The template is split on ',' (segments). For each segment, every
    {var} placeholder is resolved against `attributes`. If any placeholder
    in the segment resolves to empty/missing, the whole segment is dropped
    — so a missing key/BPM/whatever doesn't leave dangling punctuation.

    Segments without any placeholders (e.g. "TrackType: Music") always
    appear.
    """
    if not template:
        return ""
    out_segments: List[str] = []
    for raw_segment in template.split(","):
        segment = raw_segment.strip()
        if not segment:
            continue
        var_names = _TEMPLATE_VAR_RE.findall(segment)
        if var_names:
            resolved = {n: _render_value(n, attributes.get(n)) for n in var_names}
            if any(not v for v in resolved.values()):
                continue  # drop the segment — one of its vars is missing
            segment = _TEMPLATE_VAR_RE.sub(
                lambda m: resolved[m.group(1)],
                segment,
            )
        out_segments.append(segment)
    return ", ".join(out_segments)


def resolve_prompt_template(session: "ProjectSession") -> str:
    """Return the active template string for the project's selected preset.

    Falls back to the music default if the stored preset id is unknown
    (e.g. someone hand-edited .project.json to a bad value).
    """
    preset_id = (session.metadata.get("prompt_template_preset")
                 or DEFAULT_PROMPT_TEMPLATE_PRESET)
    preset = PROMPT_TEMPLATE_PRESETS.get(preset_id)
    if preset is None:
        preset = PROMPT_TEMPLATE_PRESETS[DEFAULT_PROMPT_TEMPLATE_PRESET]
    return preset["template"]


def update_project_template_preset(name: str, preset_id: str) -> Dict[str, Any]:
    """Persist the user-selected preset id and return updated project state."""
    if not isinstance(preset_id, str) or preset_id not in PROMPT_TEMPLATE_PRESETS:
        valid = ", ".join(PROMPT_TEMPLATE_PRESETS.keys())
        raise ValueError(f"Unknown preset id: {preset_id!r}. Valid: {valid}")
    session = _get_or_load_session(name)
    with session.lock:
        session.metadata["prompt_template_preset"] = preset_id
        # Drop the legacy free-form field so we stop carrying two parallel
        # ways to configure annotation shape.
        session.metadata.pop("prompt_template", None)
        _write_metadata(name, session.metadata)
    return get_project(name)


# ---------- Waveform peaks --------------------------------------------------


def _compute_peaks(audio_path: Path, n: int) -> Tuple[List[float], float]:
    """Return N normalized peak amplitudes + duration in seconds.

    Reads N short blocks at evenly spaced offsets via soundfile.seek instead
    of decoding the whole file. ~40x faster than librosa.load on a typical
    30s clip; bounded I/O regardless of file length (a 5-minute clip costs
    the same as a 30s one).

    Falls back to the shared decoder (app/core/audio/decode.py) for formats
    soundfile can't open (m4a/AAC, via PyAV).
    """
    import numpy as np
    try:
        import soundfile as sf
        with sf.SoundFile(str(audio_path)) as src:
            total = src.frames
            sr = src.samplerate
            if total == 0:
                return ([0.0] * n, 0.0)
            duration = float(total / sr)
            # ~6 buckets-worth of samples per probe gives stable peaks without
            # devolving into "read the whole file."
            block = max(256, total // (n * 6))
            peaks = np.zeros(n, dtype="float32")
            for i in range(n):
                center = int((i + 0.5) * total / n)
                start = max(0, center - block // 2)
                src.seek(start)
                data = src.read(block, dtype="float32", always_2d=False)
                if data.ndim > 1:
                    data = data.max(axis=1)
                if len(data):
                    peaks[i] = float(np.abs(data).max())
            max_peak = float(peaks.max())
            if max_peak > 0:
                peaks = peaks / max_peak
            return (peaks.tolist(), duration)
    except Exception as exc:
        logger.debug("soundfile peak path failed for %s (%s); falling back to the full decoder", audio_path.name, exc)

    # Fallback: the shared decoder handles every format we accept (m4a/AAC via
    # PyAV), at the cost of a full-file decode + resample. Slower but bulletproof.
    from app.core.audio.decode import load_mono
    y, sr = load_mono(audio_path, 8000)
    if len(y) == 0:
        return ([0.0] * n, 0.0)
    duration = float(len(y) / sr)
    chunks = np.array_split(y, n)
    peaks = np.array([float(np.abs(c).max()) if len(c) else 0.0 for c in chunks])
    max_peak = peaks.max()
    if max_peak > 0:
        peaks = peaks / max_peak
    return (peaks.tolist(), duration)


def get_or_compute_peaks(
    session: ProjectSession,
    file_name: str,
    audio_path: Path,
    n: int = 200,
) -> Tuple[List[float], float]:
    """Memoized per-session peak computation. Cache key is `file_name:N`."""
    cache_key = f"{file_name}:{n}"
    cached = session.peaks_cache.get(cache_key)
    if cached is not None:
        return cached
    result = _compute_peaks(audio_path, n)
    session.peaks_cache[cache_key] = result
    return result


# ---------- Health checks ---------------------------------------------------


def _clip_duration_sec(audio_path: Path) -> Optional[float]:
    """Cheap duration probe — header read, no decode (any accepted format)."""
    from app.core.audio.decode import audio_duration
    return audio_duration(audio_path)


def compute_health(
    name: str,
    short_threshold_sec: float = 1.0,
) -> Dict[str, Any]:
    """Per-clip checks that surface dataset problems before training.

    Note: we don't flag "too long" clips. The SA3 dataloader handles them
    via random-crop per __getitem__ — long files just get sampled at
    different windows across epochs. Slicing remains useful for annotation
    granularity and CLAP's 10s window, but it's not a correctness issue.

    We also don't flag mixed sample rates or loudness: SA3 resamples every
    file to its model rate (T.Resample in its dataset loader) and Fragmenta
    enables SA3's built-in -16 LUFS VolumeNorm at train/pre-encode time, so
    both are handled automatically downstream.

    short_threshold_sec defaults to 1s — clips below this end up mostly
    silence-padded into the training window.
    """
    from collections import defaultdict

    # What training reads (the app-wide list, the same one ingest uses). A clip
    # outside it — only possible for projects made by older versions — would
    # be skipped at train time, so surface it here.
    from app.core.training.sa3_lora_runner import SA3_AUDIO_EXTENSIONS

    session = _get_or_load_session(name)
    with session.lock:
        clips = list(session.clips.values())

    empty_prompts: List[str] = []
    too_short: List[str] = []
    unsupported_format: List[str] = []
    prompt_groups: Dict[str, List[str]] = defaultdict(list)

    for c in clips:
        if not (c.prompt or "").strip():
            empty_prompts.append(c.file_name)
        else:
            prompt_groups[c.prompt.strip().lower()].append(c.file_name)

        ext = Path(c.file_name).suffix.lower()
        if ext not in SA3_AUDIO_EXTENSIONS:
            unsupported_format.append(c.file_name)

        # Duration (header-only, ~free) — only used for the too-short check now.
        dur = session.duration_cache.get(c.file_name)
        if dur is None:
            dur = _clip_duration_sec(Path(c.path))
            if dur is not None:
                session.duration_cache[c.file_name] = dur
        if dur is not None and dur < short_threshold_sec:
            too_short.append(c.file_name)

    # --- Duplicate annotations: any non-empty prompt shared by 2+ clips.
    dup_groups = [files for files in prompt_groups.values() if len(files) > 1]
    dup_files = sorted({f for group in dup_groups for f in group})

    empty_prompts.sort()
    too_short.sort()
    unsupported_format.sort()

    return {
        "total_clips": len(clips),
        "empty_prompts": {"count": len(empty_prompts), "files": empty_prompts},
        "too_short": {
            "count": len(too_short),
            "threshold_sec": short_threshold_sec,
            "files": too_short,
        },
        "unsupported_format": {
            "count": len(unsupported_format),
            "accepted": sorted(SA3_AUDIO_EXTENSIONS),
            "files": unsupported_format,
        },
        "duplicate_annotations": {
            "count": len(dup_files),
            "group_count": len(dup_groups),
            "files": dup_files,
        },
    }


# ---------- Slicing ---------------------------------------------------------


def slice_clip(
    name: str,
    file_name: str,
    target_sec: float,
    overlap_sec: float,
    strategy: str,
    cut_points: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Split one clip into N children. Disk-level — happens immediately.

    With `cut_points` (seconds, placed by hand in the Slice dialog) the
    pieces run cut to cut; otherwise `target_sec` + `strategy` place them.

    The parent file (and its sidecar) is deleted. Each child:
      - lives in the project folder as `<stem>__NNN.wav`
      - inherits the parent's in-memory prompt verbatim
      - is uncommitted (so Discard rolls it back)
      - keeps `parent=<parent_file_name>` in its session state

    Discard cannot recover the parent file from children — same rule as
    delete_clip. Commit makes the slice permanent.
    """
    from app.backend.data.slicing import plan_slices, plans_from_cuts, write_slices

    session = _get_or_load_session(name)
    proj_path = project_path(name)

    # Same guard as delete_clip: the route accepts `<path:file_name>` so reject
    # traversal and require the clip to be tracked before we resolve/unlink it.
    with session.lock:
        if file_name not in session.clips:
            raise FileNotFoundError(f"Clip not found in project '{name}': {file_name}")
    audio_path = _safe_clip_path(proj_path, file_name)

    if not audio_path.exists():
        raise FileNotFoundError(f"Clip not on disk: {file_name}")

    if cut_points is not None:
        duration = _clip_duration_sec(audio_path)
        if not duration:
            from app.core.audio.decode import load_mono
            y, sr = load_mono(audio_path, 22050)
            duration = float(len(y) / sr) if len(y) else 0.0
        plans = plans_from_cuts(duration, cut_points, overlap_sec)
    else:
        plans = plan_slices(audio_path, target_sec, overlap_sec, strategy)
    if cut_points is None and len(plans) <= 1:
        raise ValueError(
            f"{file_name} is shorter than the target duration "
            f"({target_sec:.1f}s); nothing to slice."
        )

    stem = audio_path.stem
    children = write_slices(audio_path, plans, proj_path, stem)
    if not children:
        raise RuntimeError("Slice produced no children — check the audio file.")

    with session.lock:
        parent_clip = session.clips.get(file_name)
        inherited_prompt = parent_clip.prompt if parent_clip else ""

        # Remove the parent from session + disk.
        session.clips.pop(file_name, None)
        for key in list(session.peaks_cache):
            if key.startswith(f"{file_name}:"):
                del session.peaks_cache[key]
        session.duration_cache.pop(file_name, None)
        sidecar = _sidecar_for(audio_path)
        if audio_path.exists():
            audio_path.unlink()
        if sidecar.exists():
            sidecar.unlink()
        committed = session.metadata.get("committed_files") or []
        if file_name in committed:
            session.metadata["committed_files"] = [f for f in committed if f != file_name]

        # Register children as uncommitted clips with parent linkage.
        for child_path in children:
            session.clips[child_path.name] = ClipState(
                file_name=child_path.name,
                path=str(child_path),
                prompt=inherited_prompt,
                committed_prompt="",
                committed=False,
                parent=file_name,
            )

    # Slicing replaces the parent's audio with N children → any cached
    # latents reference the deleted parent and are now misaligned.
    _invalidate_latents(name)

    return {
        "parent": file_name,
        "children": [
            {"file_name": p.name, "start_sec": pl.start_sec, "end_sec": pl.end_sec}
            for p, pl in zip(children, plans)
        ],
        "project": get_project(name),
    }
