"""Read annotations for a project's clips from a metadata file.

A dataset often arrives as a folder of audio plus one file describing it:
a CSV or TSV with a file-name column and a description column, a JSON list of
objects, a JSON object keyed by file name, or JSON Lines. This module turns
any of those into a table, guesses which column names the file and which
holds the text, and matches rows to clips by file name.

Nothing here touches a project: `plan()` only says what an import would do,
and the caller applies `plan()["prompts"]` through the project session.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.backend.data.auto_annotator import AUDIO_EXTENSIONS

MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 500_000
LIST_CAP = 200          # names sent back per list; the counts are always exact
MODES = ("empty", "replace", "append")

_FILE_NAMES = ("file_name", "filename", "file", "path", "filepath", "file_path", "audio", "audio_file",
               "audio_path", "audiofile", "wav", "name", "clip", "track", "id", "fname", "location", "relpath")
_TEXT_NAMES = ("caption", "captions", "description", "descriptions", "prompt", "prompts", "text", "annotation",
               "annotations", "tags", "tag", "label", "labels", "comment", "comments", "notes", "title", "sentence")
_SLICE_SUFFIX = re.compile(r"__\d{3,}$")


class AnnotationFileError(ValueError):
    """The file can't be read as a table of annotations. The message is shown as is."""


# ---------- reading the file -------------------------------------------------


def _decode(data: bytes) -> str:
    if data[:3] == b"\xef\xbb\xbf":
        return data[3:].decode("utf-8", errors="replace")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")   # what Excel on Windows writes


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(c for c in (_cell(v) for v in value) if c)
    return json.dumps(value, ensure_ascii=False)


def _looks_like_audio(value: str) -> bool:
    return value.strip().lower().endswith(AUDIO_EXTENSIONS)


def _table_from_objects(items: Sequence[Any]) -> Tuple[List[str], List[Dict[str, str]]]:
    columns: List[str] = []
    rows: List[Dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        row = {}
        for key, value in item.items():
            key = str(key).strip()
            if not key:
                continue
            if key not in columns:
                columns.append(key)
            row[key] = _cell(value)
        if row:
            rows.append(row)
    return columns, rows


def _table_from_json(value: Any) -> Tuple[List[str], List[Dict[str, str]]]:
    if isinstance(value, dict):
        # {"data": [...]} and the like: one key holding the list.
        lists = [v for v in value.values() if isinstance(v, list) and v and all(isinstance(i, dict) for i in v)]
        if len(lists) == 1 and len(value) <= 3:
            return _table_from_objects(lists[0])
        # {"kick.wav": "a punchy kick", ...} or {"kick.wav": {"caption": ...}, ...}
        items = []
        for name, entry in value.items():
            if isinstance(entry, dict):
                items.append({"file_name": name, **entry})
            else:
                items.append({"file_name": name, "description": entry})
        return _table_from_objects(items)
    if isinstance(value, list):
        return _table_from_objects(value)
    raise AnnotationFileError("This JSON file isn't a list of entries or an object keyed by file name.")


def _table_from_delimited(text: str, delimiter: Optional[str]) -> Tuple[List[str], List[Dict[str, str]]]:
    sample = text[:20000]
    if delimiter is None:
        first = next((ln for ln in sample.splitlines() if ln.strip()), "")
        counts = {d: first.count(d) for d in ("\t", ",", ";", "|")}
        delimiter = max(counts, key=counts.get) if any(counts.values()) else ","
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    raw = [r for r in reader if any(c.strip() for c in r)]
    if not raw:
        return [], []
    width = max(len(r) for r in raw)
    # A first row that already names an audio file is data, not a header.
    if any(_looks_like_audio(c) for c in raw[0]):
        columns = [f"Column {i + 1}" for i in range(width)]
        body = raw
    else:
        columns, seen = [], {}
        for i in range(width):
            name = raw[0][i].strip() if i < len(raw[0]) else ""
            name = name or f"Column {i + 1}"
            seen[name] = seen.get(name, 0) + 1
            columns.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
        body = raw[1:]
    rows = [{columns[i]: (r[i].strip() if i < len(r) else "") for i in range(width)} for r in body]
    return columns, rows


def parse(data: bytes, filename: str = "") -> Dict[str, Any]:
    """{"columns": [...], "rows": [{column: text}]} from a metadata file."""
    if len(data) > MAX_BYTES:
        raise AnnotationFileError("This file is too large to be an annotation list (over 50 MB).")
    text = _decode(data).replace("\x00", "")
    if not text.strip():
        raise AnnotationFileError("This file is empty.")
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    stripped = text.lstrip()

    columns: List[str] = []
    rows: List[Dict[str, str]] = []
    if ext == "json" or (ext not in ("csv", "tsv", "tab", "jsonl", "ndjson") and stripped[:1] in "[{"):
        try:
            columns, rows = _table_from_json(json.loads(text))
        except ValueError:
            if ext == "json" and "\n" not in stripped.strip():
                raise AnnotationFileError("This JSON file couldn't be read.")
            ext = "jsonl"   # many ".json" datasets are really one object per line
    if not rows and (ext in ("jsonl", "ndjson") or (ext not in ("csv", "tsv", "tab") and stripped[:1] == "{")):
        items = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except ValueError:
                continue
        columns, rows = _table_from_objects(items)
        if not rows and ext in ("json", "jsonl", "ndjson"):
            raise AnnotationFileError("This JSON file couldn't be read.")
    if not rows:
        columns, rows = _table_from_delimited(text, "\t" if ext in ("tsv", "tab") else None)
    if not rows or not columns:
        raise AnnotationFileError("No rows found in this file.")
    if len(rows) > MAX_ROWS:
        raise AnnotationFileError(f"This file has more than {MAX_ROWS:,} rows.")
    return {"columns": columns, "rows": rows}


# ---------- which column is which --------------------------------------------


def _norm_header(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _by_header(columns: Sequence[str], wanted: Sequence[str], skip: Optional[str] = None) -> Optional[str]:
    normed = {c: _norm_header(c) for c in columns if c != skip}
    for want in wanted:
        for col, norm in normed.items():
            if norm == want:
                return col
    for want in wanted:
        for col, norm in normed.items():
            if want in norm.split("_"):
                return col
    return None


def guess_columns(columns: Sequence[str], rows: Sequence[Dict[str, str]],
                  clip_names: Sequence[str] = ()) -> Tuple[Optional[str], Optional[str]]:
    """(file column, text column). Content beats header names for the file
    column: the one whose values match the most clips wins."""
    sample = rows[:2000]
    file_col = None
    if clip_names:
        keys = set(_clip_index(clip_names))
        hits = {c: sum(1 for r in sample if _key(r.get(c, "")) in keys) for c in columns}
        best = max(hits, key=hits.get) if hits else None
        if best and hits[best] > 0:
            file_col = best
    if file_col is None:
        audio = {c: sum(1 for r in sample if _looks_like_audio(r.get(c, ""))) for c in columns}
        best = max(audio, key=audio.get) if audio else None
        file_col = best if best and audio[best] > 0 else _by_header(columns, _FILE_NAMES)
    if file_col is None and columns:
        file_col = columns[0]

    text_col = _by_header(columns, _TEXT_NAMES, skip=file_col)
    if text_col is None:
        # The wordiest other column.
        lengths = {c: sum(len(r.get(c, "")) for r in sample) for c in columns if c != file_col}
        text_col = max(lengths, key=lengths.get) if lengths and max(lengths.values()) > 0 else None
    return file_col, text_col


# ---------- matching rows to clips -------------------------------------------


def _key(value: str) -> str:
    """How a file name is compared: no folders, no audio extension, no case."""
    name = re.split(r"[\\/]", value.strip())[-1].strip()
    lower = name.lower()
    for ext in AUDIO_EXTENSIONS:
        if lower.endswith(ext):
            name = name[: -len(ext)]
            break
    return name.casefold()


def _clip_index(clip_names: Sequence[str]) -> Dict[str, List[str]]:
    index: Dict[str, List[str]] = {}
    for name in clip_names:
        index.setdefault(_key(name), []).append(name)
    return index


def _row_text(row: Dict[str, str], text_col: str, extra: Sequence[str]) -> str:
    parts = [row.get(text_col, "").strip()] if text_col else []
    parts += [f"{col}: {row[col].strip()}" for col in extra if row.get(col, "").strip()]
    return ", ".join(p for p in parts if p)


def plan(table: Dict[str, Any], clips: Dict[str, str], file_col: str, text_col: Optional[str],
         extra_cols: Sequence[str] = (), mode: str = "empty") -> Dict[str, Any]:
    """What importing `table` into `clips` ({file_name: current prompt}) would do.

    Rows match clips by file name, ignoring folders, case and the audio
    extension. Pieces sliced from a clip (`name__003.wav`) take their source
    clip's row. A row whose name fits two clips (kick.wav and kick.flac) is
    only used when it names the extension; otherwise both are left alone.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown import mode: {mode}")
    columns = table["columns"]
    if file_col not in columns:
        raise ValueError("Pick the column that holds the file names.")
    if text_col is not None and text_col not in columns:
        raise ValueError("Pick the column that holds the descriptions.")
    extra = [c for c in extra_cols if c in columns and c not in (file_col, text_col)]
    if text_col is None and not extra:
        raise ValueError("Pick the column that holds the descriptions.")

    index = _clip_index(list(clips))
    exact = {name.casefold(): name for name in clips}
    found: Dict[str, str] = {}          # clip -> text from the file
    unmatched_rows: List[str] = []
    ambiguous: List[str] = []
    empty_rows = 0
    duplicate_rows = 0

    def assign(clip: str, text: str) -> None:
        nonlocal duplicate_rows
        if clip in found:
            duplicate_rows += 1          # the first row for a clip wins
        else:
            found[clip] = text

    for row in table["rows"]:
        raw = row.get(file_col, "").strip()
        if not raw:
            continue
        text = _row_text(row, text_col or "", extra)
        base = re.split(r"[\\/]", raw)[-1].strip()
        targets = index.get(_key(raw), [])
        if len(targets) > 1:
            named = exact.get(base.casefold())
            targets = [named] if named else []
            if not named:
                ambiguous.append(base)
                continue
        if not targets:
            unmatched_rows.append(base)
            continue
        if not text:
            empty_rows += 1
            continue
        assign(targets[0], text)

    # Slices of a clip that has a row but no clip of its own any more.
    by_key = {}
    for row in table["rows"]:
        k = _key(row.get(file_col, ""))
        if k and k not in by_key:
            by_key[k] = row
    for clip in clips:
        if clip in found:
            continue
        parent = _SLICE_SUFFIX.sub("", _key(clip))
        if parent != _key(clip) and parent in by_key and parent not in index:
            text = _row_text(by_key[parent], text_col or "", extra)
            if text:
                found[clip] = text
    sliced_parents = {_SLICE_SUFFIX.sub("", _key(c)) for c in found if _SLICE_SUFFIX.search(_key(c))}
    unmatched_rows = [r for r in unmatched_rows if _key(r) not in sliced_parents]

    prompts: Dict[str, str] = {}
    kept = 0
    for clip, text in found.items():
        current = (clips.get(clip) or "").strip()
        if mode == "empty" and current:
            kept += 1
            continue
        new = text if mode != "append" or not current else f"{current}, {text}"
        if new != (clips.get(clip) or ""):
            prompts[clip] = new

    unmatched_clips = sorted(c for c in clips if c not in found)
    sample = [{"file_name": c, "text": t} for c, t in list(found.items())[:5]]
    return {
        "prompts": prompts,
        "rows": len(table["rows"]),
        "matched": len(found),
        "will_change": len(prompts),
        "kept": kept,
        "unmatched_clips": unmatched_clips[:LIST_CAP],
        "unmatched_clip_count": len(unmatched_clips),
        "unmatched_rows": unmatched_rows[:LIST_CAP],
        "unmatched_row_count": len(unmatched_rows),
        "ambiguous": ambiguous[:LIST_CAP],
        "ambiguous_count": len(ambiguous),
        "empty_rows": empty_rows,
        "duplicate_rows": duplicate_rows,
        "sample": sample,
    }
