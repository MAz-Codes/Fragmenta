"""Annotations from a metadata file (app/backend/data/annotation_import.py).

Reading CSV / TSV / JSON / JSON Lines, guessing the columns, matching rows to
clips, the three modes, and the route end to end on a real project in a
scratch projects folder: preview changes nothing, apply is one Undo step, and
adding a folder picks up the .txt beside each audio file.

Run:  ./venv/bin/python tests/test_annotation_import.py
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp(prefix="fragmenta-annot-"))
os.environ["FRAGMENTA_PROJECTS_DIR"] = str(TMP / "projects")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from app.backend.data import annotation_import as ai  # noqa: E402

fails = []


def chk(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def audio(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros((4410, 2), dtype=np.float32), 44100)


CLIPS = {"Kick_01.wav": "", "snare 02.flac": "", "pad.wav": "old pad", "hat.wav": "", "hat.flac": "",
         "long__000.wav": "", "long__001.wav": ""}

print("=== reading files ===")
t = ai.parse(b"filename,caption,bpm\nkick_01.wav,a punchy kick,120\nsnare 02,\"snare, with a comma\",98\n", "meta.csv")
chk("CSV with a header", t["columns"] == ["filename", "caption", "bpm"] and len(t["rows"]) == 2, t)
chk("quoted commas stay in one cell", t["rows"][1]["caption"] == "snare, with a comma")
t = ai.parse("file;text\nkick_01.wav;gro\u00dfe Trommel\n".encode("cp1252"), "excel.csv")
chk("semicolons and a Windows encoding (Excel)", t["rows"][0]["text"] == "gro\u00dfe Trommel", t)
t = ai.parse("\ufeffname\tdescription\npad\tsoft pad\n".encode("utf-8"), "meta.tsv")
chk("TSV with a byte-order mark", t["columns"] == ["name", "description"] and t["rows"][0]["description"] == "soft pad", t)
t = ai.parse("name\tdescription\npad\tsoft pad\n".encode("utf-16"), "meta.txt")
chk("UTF-16", t["rows"][0]["description"] == "soft pad", t)
t = ai.parse(b"kick_01.wav,a punchy kick\npad.wav,soft pad\n", "noheader.csv")
chk("no header row: both rows are data", len(t["rows"]) == 2 and t["columns"] == ["Column 1", "Column 2"], t)
t = ai.parse(b'a.wav,"line one\nline two"\n', "multi.csv")
chk("a line break inside quotes stays in its cell", len(t["rows"]) == 1 and "line two" in t["rows"][0]["Column 2"])
t = ai.parse(json.dumps([{"path": "x/kick_01.wav", "caption": "k", "tags": ["a", "b"], "bpm": 120.0}]).encode(), "m.json")
chk("JSON list; lists and numbers become text", t["rows"][0]["tags"] == "a, b" and t["rows"][0]["bpm"] == "120", t)
t = ai.parse(json.dumps({"kick_01.wav": "k", "pad.wav": "p"}).encode(), "m.json")
chk("JSON object keyed by file name", t["columns"] == ["file_name", "description"] and len(t["rows"]) == 2, t)
t = ai.parse(json.dumps({"kick_01.wav": {"caption": "k", "genre": "techno"}}).encode(), "m.json")
chk("JSON object of objects", t["rows"][0] == {"file_name": "kick_01.wav", "caption": "k", "genre": "techno"}, t)
t = ai.parse(json.dumps({"data": [{"file": "pad.wav", "text": "p"}]}).encode(), "m.json")
chk('JSON {"data": [...]}', t["rows"] == [{"file": "pad.wav", "text": "p"}], t)
t = ai.parse(b'{"file": "pad.wav", "text": "p"}\n{"file": "hat.wav", "text": "h"}\n', "m.jsonl")
chk("JSON Lines", len(t["rows"]) == 2, t)
t = ai.parse(b'{"file": "pad.wav", "text": "p"}\n{"file": "hat.wav", "text": "h"}\n', "m.json")
chk("JSON Lines saved as .json", len(t["rows"]) == 2, t)
for bad, why in ((b"", "empty"), (b"   \n", "blank"), (b"{not json", "broken JSON")):
    try:
        ai.parse(bad, "m.json")
        chk(f"{why} file is refused", False)
    except ai.AnnotationFileError:
        chk(f"{why} file is refused", True)

print("=== which column is which ===")
t = ai.parse(b"id,title,audio_path,caption\n7,Song,sub/kick_01.wav,a kick\n", "m.csv")
chk("file column by content, text column by name", ai.guess_columns(t["columns"], t["rows"], list(CLIPS)) == ("audio_path", "caption"))
t = ai.parse(b"track,what it sounds like\nkick_01,a long sentence about a kick\n", "m.csv")
chk("names without extensions still match clips; wordiest column is the text",
    ai.guess_columns(t["columns"], t["rows"], list(CLIPS)) == ("track", "what it sounds like"))
t = ai.parse(b"filename,prompt\nother.wav,x\n", "m.csv")
chk("nothing matches: falls back to header names", ai.guess_columns(t["columns"], t["rows"], list(CLIPS)) == ("filename", "prompt"))

print("=== matching ===")
t = ai.parse(b"file,caption,genre,bpm\n"
             b"C:\\data\\KICK_01.WAV,a punchy kick,techno,120\n"
             b"sub/snare 02,a snare,,98\n"
             b"pad.wav,new pad,ambient,\n"
             b"hat,which hat?,,\n"
             b"hat.flac,the flac hat,,\n"
             b"long.wav,a long take,,\n"
             b"ghost.wav,not in the project,,\n"
             b"kick_01.wav,a second row for the kick,,\n"
             b"pad.mp3,,,\n", "m.csv")
p = ai.plan(t, CLIPS, "file", "caption")
got = p["prompts"]
chk("folders, case and extension are ignored", got.get("Kick_01.wav") == "a punchy kick" and got.get("snare 02.flac") == "a snare", got)
chk("fill-only-empty leaves a written annotation alone", "pad.wav" not in got and p["kept"] == 1, got)
chk("a name that fits two clips is used only with its extension",
    got.get("hat.flac") == "the flac hat" and "hat.wav" not in got and p["ambiguous"] == ["hat"], (got, p["ambiguous"]))
chk("pieces sliced from a clip take its row", got.get("long__000.wav") == got.get("long__001.wav") == "a long take", got)
chk("rows without a clip are listed", p["unmatched_rows"] == ["ghost.wav"], p["unmatched_rows"])
chk("clips without a row are listed", p["unmatched_clips"] == ["hat.wav"], p["unmatched_clips"])
chk("the first row for a clip wins", p["duplicate_rows"] == 1 and got["Kick_01.wav"] == "a punchy kick")
chk("counts", p["matched"] == 6 and p["will_change"] == 5 and p["rows"] == 9, {k: p[k] for k in ("matched", "will_change", "rows")})
p = ai.plan(t, CLIPS, "file", "caption", mode="replace")
chk("replace overwrites", p["prompts"]["pad.wav"] == "new pad" and p["kept"] == 0)
p = ai.plan(t, CLIPS, "file", "caption", mode="append")
chk("append adds after what's there", p["prompts"]["pad.wav"] == "old pad, new pad" and p["prompts"]["Kick_01.wav"] == "a punchy kick")
p = ai.plan(t, CLIPS, "file", "caption", ["genre", "bpm", "nope"], "replace")
chk("extra columns are added as Name: value, empty ones left out",
    p["prompts"]["Kick_01.wav"] == "a punchy kick, genre: techno, bpm: 120" and p["prompts"]["snare 02.flac"] == "a snare, bpm: 98", p["prompts"])
p = ai.plan(t, CLIPS, "file", None, ["genre"], "replace")
chk("extra columns alone work", p["prompts"] == {"Kick_01.wav": "genre: techno", "pad.wav": "genre: ambient"}, p["prompts"])
for args, why in (((t, CLIPS, "nope", "caption"), "unknown file column"), ((t, CLIPS, "file", None), "no text column"),
                  ((t, CLIPS, "file", "caption", (), "sideways"), "unknown mode")):
    try:
        ai.plan(*args)
        chk(f"{why} is refused", False)
    except ValueError:
        chk(f"{why} is refused", True)
big = ai.parse(("file,caption\n" + "".join(f"missing_{i}.wav,x\n" for i in range(1000))).encode(), "big.csv")
p = ai.plan(big, CLIPS, "file", "caption")
chk("long lists are capped, counts stay exact", len(p["unmatched_rows"]) == ai.LIST_CAP and p["unmatched_row_count"] == 1000)

print("=== adding a folder picks up .txt files ===")
from app.backend.data import projects  # noqa: E402

src = TMP / "source"
for name in ("kick_01.wav", "snare 02.wav", "pad.wav", "sub/deep.wav"):
    audio(src / name)
(src / "kick_01.txt").write_text("a kick\nfrom a text file\n", encoding="utf-8")
(src / "sub" / "deep.txt").write_text("deep one", encoding="utf-8")
(src / "README.txt").write_text("not an annotation", encoding="utf-8")
projects.create_project("demo")
r = projects.ingest_folder("demo", src, "copy")
now = projects.clip_prompts("demo")
chk("the .txt beside a file becomes its annotation, line breaks flattened",
    now["kick_01.wav"] == "a kick from a text file" and now["deep.wav"] == "deep one" and r["annotated"] == 2, (now, r))
chk("files without one start empty; nothing is written to the project yet",
    now["pad.wav"] == "" and not (TMP / "projects" / "demo" / "kick_01.txt").exists())
chk("the source folder is untouched", (src / "kick_01.txt").read_text(encoding="utf-8").startswith("a kick"))

print("=== route ===")
from app.backend.app import app  # noqa: E402

c = app.test_client()
CSV = b"filename,caption,genre\nKICK_01,csv kick,techno\nsnare 02.wav,csv snare,\npad.wav,csv pad,ambient\nghost.wav,nobody,\n"


def post(**form):
    data = {k: v for k, v in form.items()}
    data["file"] = (io.BytesIO(CSV), "meta.csv")
    return c.post("/api/projects/demo/annotations/import", data=data, content_type="multipart/form-data")


r = post()
j = r.get_json()
chk("preview: columns guessed, counts right", r.status_code == 200 and j["file_column"] == "filename" and j["text_column"] == "caption"
    and j["matched"] == 3 and j["will_change"] == 2 and j["kept"] == 1 and j["unmatched_rows"] == ["ghost.wav"]
    and j["unmatched_clips"] == ["deep.wav"] and j["clip_count"] == 4, j)
chk("preview changes nothing", projects.clip_prompts("demo") == now and "prompts" not in j and not j.get("applied"))
r = post(apply="1", mode="replace", extra_columns=json.dumps(["genre"]))
j = r.get_json()
after = projects.clip_prompts("demo")
chk("apply: prompts set, project returned", j["applied"] and j["updated"] == 3 and after["kick_01.wav"] == "csv kick, genre: techno"
    and after["snare 02.wav"] == "csv snare" and j["project"]["inject_undo_depth"] == 1, (j.get("updated"), after))
chk("still in memory only", not list((TMP / "projects" / "demo").glob("*.txt")))
u = c.post("/api/projects/demo/clips/prompt/undo").get_json()
chk("one Undo takes the whole import back", u["restored"] == 3 and projects.clip_prompts("demo") == now, u)
post(apply="1", mode="replace")
projects.update_clip_prompt("demo", "pad.wav", "edited by hand")
u = c.post("/api/projects/demo/clips/prompt/undo").get_json()
chk("Undo leaves a clip edited since", u["restored"] == 2 and u["skipped"] == 1 and projects.clip_prompts("demo")["pad.wav"] == "edited by hand", u)
chk("no file → 400", c.post("/api/projects/demo/annotations/import", data={}, content_type="multipart/form-data").status_code == 400)
chk("unknown project → 404", c.post("/api/projects/nope/annotations/import", data={"file": (io.BytesIO(CSV), "m.csv")},
                                    content_type="multipart/form-data").status_code == 404)
chk("unreadable file → 400 with a message",
    c.post("/api/projects/demo/annotations/import", data={"file": (io.BytesIO(b""), "m.csv")},
           content_type="multipart/form-data").get_json().get("error") == "This file is empty.")
chk("bad column → 400", post(file_column="nope").status_code == 400)
post(apply="1", mode="replace")
projects.commit_project("demo")
chk("after Commit the annotations are the .txt files training reads",
    (TMP / "projects" / "demo" / "kick_01.txt").read_text(encoding="utf-8").strip() == "csv kick")

print(f"\n{'All annotation-import tests passed.' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
