"""The first-run starter card's state, and pausing a download.

Pure stdlib + the project venv; no pytest, network or model needed. Run:
    venv/bin/python tests/test_starter_model.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from huggingface_hub import constants as hf_constants  # noqa: E402

from app.backend import starter_model as starter  # noqa: E402
from app.core import model_manager as mm  # noqa: E402

STARTER = starter.STARTER_MODEL
NO_DEPLOY = {"FRAGMENTA_DOCKER": "0", "FRAGMENTA_HF_SPACE": "0", "SPACE_ID": ""}


class Env:
    """A real ModelManager on an empty folder, with state kept in a temp file."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        config = SimpleNamespace(get_path=lambda name: self.root / "pretrained")
        self.saved_env = {k: os.environ.get(k) for k in (
            "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_XET_CACHE", "HF_HUB_DISABLE_SHARED_BLOBS")}
        self.manager = mm.ModelManager(config)
        self.patches = [mock.patch.object(starter, "_state_path", return_value=self.root / "state.json"),
                        mock.patch.dict(os.environ, NO_DEPLOY)]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
        for k, v in self.saved_env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.tmp.cleanup()

    def install(self, model_id=STARTER):
        snap = self.manager._local_dir_for(model_id) / "snapshots" / "abc"
        (snap / "t5gemma-b-b-ul2").mkdir(parents=True, exist_ok=True)
        (snap / "model.safetensors").write_bytes(b"x" * 10)
        (snap / "t5gemma-b-b-ul2" / "config.json").write_text("{}")

    def status(self):
        return starter.status(self.manager)

    def accept(self):
        starter._save_state(accepted_terms_version=starter.TERMS_VERSION)


def job(status="running", model_id=STARTER, error=None, downloaded=0):
    return {"job_id": "j", "model_id": model_id, "status": status, "error": error,
            "downloaded_bytes": downloaded, "started_at": "2026-10-30T10:00:00"}


# --- when the card shows ------------------------------------------------------

def test_no_model_shows_the_card():
    with Env() as e:
        s = e.status()
    assert s["show"] and s["phase"] == "idle" and not s["terms_accepted"] and not s["returning"]


def test_any_generation_model_hides_it():
    for model_id in (STARTER, "sa3-small-music", "sa3-medium", "sa3-small-sfx-base"):
        with Env() as e:
            with mock.patch.object(e.manager, "is_model_downloaded", side_effect=lambda m: m == model_id):
                s = e.status()
        assert not s["show"] and s["installed"], model_id


def test_the_annotation_tool_isnt_a_model():
    with Env() as e:
        with mock.patch.object(e.manager, "is_model_downloaded", side_effect=lambda m: m == "clap-music"):
            assert e.status()["show"]


def test_closing_is_not_recorded_so_it_comes_back():
    """The card has no "closed" state to save: only a model or a download hides it."""
    with Env() as e:
        first = e.status()
        assert first["show"]
        assert not (e.root / "state.json").exists()
        assert e.status()["show"]


def test_downloading_another_model_hides_it():
    with Env() as e:
        other = mm._DownloadJob(job_id="o", model_id="sa3-small-music", status="running")
        e.manager._jobs["o"] = other
        assert not e.status()["show"]


def test_it_comes_back_if_that_other_download_fails():
    with Env() as e:
        e.manager._jobs["o"] = mm._DownloadJob(job_id="o", model_id="sa3-small-music", status="failed")
        assert e.status()["show"]


def test_not_on_the_space_or_docker():
    for env in ({"FRAGMENTA_DOCKER": "1"}, {"FRAGMENTA_HF_SPACE": "1"}, {"SPACE_ID": "x/y"}):
        with Env() as e, mock.patch.dict(os.environ, env):
            assert not e.status()["show"], env


def test_deleting_every_model_gives_the_short_version():
    with Env() as e:
        e.install()
        e.status()  # sees the model, remembers it had one
        e.manager.delete_model(STARTER)
        s = e.status()
    assert s["show"] and s["returning"]


def test_someone_who_never_used_the_card_gets_the_full_version():
    with Env() as e:
        assert not e.status()["returning"]


# --- the agreement ------------------------------------------------------------

def test_no_download_without_the_agreement():
    with Env() as e, mock.patch.object(e.manager, "start_download") as start:
        body, code = starter.start(e.manager)
        assert code == 403 and body["code"] == "terms" and not start.called
        body, code = starter.start(e.manager, accept_terms_version="1999-01-01")
        assert code == 403 and not start.called and not e.status()["terms_accepted"]


def test_agreement_is_recorded_with_its_version_and_time():
    with Env() as e, mock.patch.object(e.manager, "start_download", return_value=job()) as start:
        _body, code = starter.start(e.manager, accept_terms_version=starter.TERMS_VERSION)
        state = starter._load_state()
    assert code == 200 and state["accepted_terms_version"] == starter.TERMS_VERSION and state["accepted_at"]
    assert start.call_args.kwargs == {"keep_partial": True}


def test_resuming_needs_no_second_agreement():
    with Env() as e, mock.patch.object(e.manager, "start_download", return_value=job()):
        e.accept()
        assert starter.start(e.manager)[1] == 200


def test_new_terms_ask_again():
    with Env() as e:
        e.accept()
        with mock.patch.object(starter, "TERMS_VERSION", "2030-01-01"):
            assert not e.status()["terms_accepted"]
            assert starter.start(e.manager)[1] == 403


def test_agreement_error_is_shared_with_the_manager():
    with Env():
        assert starter.agreement_error()["code"] == "terms"
        assert starter.agreement_error("1999-01-01")["code"] == "terms"
        assert starter.agreement_error(starter.TERMS_VERSION) is None
        assert starter.agreement_error() is None  # remembered


# --- the Checkpoint Manager's download route -----------------------------------

def manager_post(e, model_id, **kwargs):
    import app.backend.app as backend
    with mock.patch.object(backend, "model_manager", e.manager), \
            mock.patch.object(backend, "_ensure_components"), \
            mock.patch.object(e.manager, "start_download", return_value=job()) as start:
        response = backend.app.test_client().post(f"/api/checkpoints/{model_id}/download", **kwargs)
    return response.status_code, start.called


def test_manager_base_model_needs_the_agreement():
    for model_id in ("sa3-small-music-base", "sa3-small-sfx-base", "sa3-medium-base"):
        with Env() as e:
            assert manager_post(e, model_id) == (403, False), model_id


def test_manager_tick_records_the_agreement_and_downloads():
    with Env() as e:
        code, started = manager_post(e, "sa3-medium-base", json={"accept_terms_version": starter.TERMS_VERSION})
        assert code == 200 and started and e.status()["terms_accepted"]


def test_manager_asks_only_once_across_all_base_models():
    with Env() as e:
        e.accept()
        assert manager_post(e, "sa3-small-sfx-base") == (200, True)


def test_manager_gated_models_and_clap_have_no_tick():
    for model_id in ("sa3-small-music", "sa3-medium", "clap-music"):
        with Env() as e:
            assert manager_post(e, model_id) == (200, True), model_id


def test_a_cross_site_form_post_cant_agree():
    with Env() as e:
        code, started = manager_post(e, "sa3-small-music-base",
                                     data=f"accept_terms_version={starter.TERMS_VERSION}",
                                     content_type="text/plain")
        assert (code, started) == (403, False) and not e.status()["terms_accepted"]


# --- disk ---------------------------------------------------------------------

def disk_free(free):
    return mock.patch.object(starter.shutil, "disk_usage", return_value=SimpleNamespace(free=free))


def test_not_enough_space_says_how_much_and_doesnt_start():
    with Env() as e, disk_free(1_000_000_000), mock.patch.object(e.manager, "start_download") as start:
        e.accept()
        body, code = starter.start(e.manager)
    assert code == 409 and body["code"] == "disk" and not start.called
    assert "need 4.5 GB, have 1.0 GB" in body["error"], body


def test_resuming_only_needs_room_for_whats_left():
    size = mm._SA3_CATALOG[STARTER]["size_bytes"]
    with Env() as e, mock.patch.object(e.manager, "start_download", return_value=job()), \
            mock.patch.object(starter, "_downloaded_so_far", return_value=size), disk_free(1_100_000_000):
        e.accept()
        assert starter.start(e.manager)[1] == 200


def test_busy_with_another_download_is_reported():
    with Env() as e, mock.patch.object(e.manager, "start_download", return_value={"error": "Another download"}):
        e.accept()
        body, code = starter.start(e.manager)
        assert code == 409 and body["code"] == "busy"
        assert starter._load_state().get("status") != "downloading"


# --- phases -------------------------------------------------------------------

def test_quitting_mid_download_comes_back_as_interrupted():
    with Env() as e:
        starter._save_state(status="downloading")
        assert e.status()["phase"] == "interrupted"


def test_a_paused_download_stays_paused_after_a_quit():
    with Env() as e:
        starter._save_state(status="paused")
        assert e.status()["phase"] == "paused"


def test_a_failed_download_says_why_in_plain_words():
    with Env() as e, mock.patch.object(e.manager, "list_jobs", return_value=[job("failed", error="ConnectError: boom")]):
        s = e.status()
    assert s["phase"] == "failed" and "internet" in s["error"]


def test_error_wording():
    cases = {
        # real text: hf-hub raises being offline as an OSError, which the job words as a disk problem
        "Couldn't write the download to disk (Got: ConnectError: [Errno 111] Connection refused\nAn error happened "
        "while trying to locate the files on the Hub ... Please check your internet connection and try again.).": "internet",
        "Not enough free disk space to download the model. Free up space": "disk space",
        "Permission denied writing to the install / data folder.": "Permission",
        "503 Server Error: Service Unavailable for url": "isn't responding",
        "something odd": "The download stopped: something odd",
        None: "The download stopped.",
    }
    for raw, expected in cases.items():
        assert expected in starter._plain_error(raw), raw


def test_progress_comes_from_the_running_job():
    with Env() as e, mock.patch.object(e.manager, "list_jobs", return_value=[job(downloaded=123)]):
        s = e.status()
    assert s["phase"] == "downloading" and s["downloaded_bytes"] == 123


def test_half_written_files_dont_count_as_progress():
    with Env() as e:
        blobs = e.manager._local_dir_for(STARTER) / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "done").write_bytes(b"x" * 100)
        (blobs / "abc.1234.incomplete").write_bytes(b"x" * 50)
        assert e.status()["downloaded_bytes"] == 100


# --- pause and cancel, through the real download job ---------------------------

def run_job(e, keep_partial, stop, seen=None):
    """A real job whose fetch writes a finished file and a partial one, then stops."""
    target = e.manager._local_dir_for(STARTER)

    def fake_snapshot(**_kwargs):
        if seen is not None:
            seen["xet_off"] = hf_constants.HF_HUB_DISABLE_XET
        blobs = target / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        (blobs / "finished").write_bytes(b"x" * 100)
        (blobs / "abc.incomplete").write_bytes(b"x" * 50)
        if stop:
            stop(the_job)
            raise mm._DownloadCancelled()
        snap = target / "snapshots" / "abc" / "t5gemma-b-b-ul2"
        snap.mkdir(parents=True, exist_ok=True)
        (snap.parent / "model.safetensors").write_bytes(b"x")
        (snap / "config.json").write_text("{}")
        return str(snap.parent)

    with mock.patch.object(mm, "snapshot_download", fake_snapshot):
        d = e.manager.start_download(STARTER, keep_partial=keep_partial)
        the_job = e.manager._jobs[d["job_id"]]
        the_job._thread.join(20)
    return the_job, target


def test_pause_keeps_what_was_fetched():
    with Env() as e:
        the_job, target = run_job(e, True, lambda j: e.manager.pause_job(j.job_id))
        assert the_job.status == "paused" and the_job.error is None
        assert (target / "blobs" / "finished").exists()


def test_cancel_removes_what_was_fetched():
    with Env() as e:
        the_job, target = run_job(e, True, lambda j: e.manager.cancel_job(j.job_id))
        assert the_job.status == "cancelled" and not target.exists()


def test_resume_clears_half_written_files_first():
    with Env() as e:
        target = e.manager._local_dir_for(STARTER)
        (target / "blobs").mkdir(parents=True)
        leftover = target / "blobs" / "old.1234.incomplete"
        leftover.write_bytes(b"x")
        run_job(e, True, None)
        assert not leftover.exists()


def test_no_download_uses_xet():
    """Xet swallows the exception that stops a job, so Cancel couldn't work."""
    before = hf_constants.HF_HUB_DISABLE_XET
    for keep_partial in (True, False):
        with Env() as e:
            seen = {}
            the_job, _target = run_job(e, keep_partial, None, seen)
            assert the_job.status == "complete" and seen["xet_off"] is True, keep_partial
    assert hf_constants.HF_HUB_DISABLE_XET == before


def clap_on_disk(e, deps=("roberta-base", "bert-base-uncased", "facebook/bart-base"), skip=()):
    """The .pt, then each text encoder in the HF cache layout, as a download writes them."""
    from app.backend.data.auto_annotator import CLAP_TEXT_DEP_FILES

    clap = e.manager.models_dir / "clap"
    clap.mkdir(parents=True, exist_ok=True)
    (clap / "music_audioset_epoch_15_esc_90.14.pt").write_bytes(b"x" * 1000)
    for repo in deps:
        repo_dir = clap / "hub" / ("models--" + repo.replace("/", "--"))
        (repo_dir / "blobs").mkdir(parents=True, exist_ok=True)
        snap = repo_dir / "snapshots/rev"
        snap.mkdir(parents=True, exist_ok=True)
        for name in CLAP_TEXT_DEP_FILES[repo]:
            if name not in skip:
                (repo_dir / "blobs" / f"blob-{name}").write_bytes(b"x" * 100)
                (snap / name).symlink_to(f"../../blobs/blob-{name}")
    return clap


def test_clap_isnt_installed_until_its_text_encoders_are():
    with Env() as e:
        clap_on_disk(e, deps=())
        assert not e.manager.is_model_downloaded("clap-music")
        clap_on_disk(e, deps=("roberta-base",))
        assert not e.manager.is_model_downloaded("clap-music")
    with Env() as e:
        clap_on_disk(e, skip=("merges.txt",))
        assert not e.manager.is_model_downloaded("clap-music")
    with Env() as e:
        clap_on_disk(e)
        assert e.manager.is_model_downloaded("clap-music")


def test_a_leftover_from_a_killed_download_doesnt_block_clap():
    """Found with a real interrupted download: the stale file outlives the resume."""
    with Env() as e:
        clap = clap_on_disk(e)
        (clap / "hub/models--roberta-base/blobs/half.incomplete").write_bytes(b"x")
        assert e.manager.is_model_downloaded("clap-music")


def test_clap_reports_its_real_size_and_deletes():
    with Env() as e:
        clap = clap_on_disk(e)
        info = e.manager.get_model_info("clap-music")
        expected = 1000 + 100 * 16  # the .pt, and the 16 files of its three text encoders
        assert info["downloaded_bytes"] == expected and info["delete_frees_bytes"] == expected
        assert e.manager.get_storage_info()["total_used_bytes"] == expected
        assert e.manager.delete_model("clap-music") and not clap.exists()
        assert not e.manager.is_model_downloaded("clap-music")
        assert not e.manager.delete_model("clap-music")


def test_a_half_downloaded_clap_says_whats_there():
    with Env() as e:
        clap_on_disk(e, deps=())
        info = e.manager.get_model_info("clap-music")
        assert not info["downloaded"] and info["on_disk_bytes"] == 1000


def test_cancelling_clap_leaves_nothing_behind():
    import threading

    with Env() as e:
        started = threading.Event()

        def fake_clap(models_dir, phase_cb=None):
            clap_on_disk(e, deps=())
            started.set()
            job._cancel_flag.wait(10)
            raise mm._DownloadCancelled()

        with mock.patch("app.backend.data.auto_annotator.download_clap_checkpoint", fake_clap):
            job_id = e.manager.start_download("clap-music")["job_id"]
            job = e.manager._jobs[job_id]
            assert started.wait(10)
            e.manager.cancel_job(job_id)
            job._thread.join(20)
        assert job.status == "cancelled" and not (e.manager.models_dir / "clap").exists()


def test_clap_download_doesnt_use_xet_either():
    with Env() as e:
        seen = {}

        def fake_clap(_models_dir, phase_cb=None):
            seen["xet_off"] = hf_constants.HF_HUB_DISABLE_XET

        with mock.patch("app.backend.data.auto_annotator.download_clap_checkpoint", fake_clap):
            d = e.manager.start_download("clap-music")
            e.manager._jobs[d["job_id"]]._thread.join(20)
        assert seen["xet_off"] is True and e.manager.get_job(d["job_id"])["status"] == "complete"


def test_clap_progress_comes_from_the_disk():
    """hf-hub's bar is off when there's no terminal, so it can't drive the bar."""
    import time

    with Env() as e:
        seen = {}

        def fake_clap(models_dir, phase_cb=None):
            (models_dir / "clap" / "a.pt.incomplete").write_bytes(b"x" * 1_000_000)
            time.sleep(1.5)
            seen["during"] = e.manager.get_job(job_id)["downloaded_bytes"]

        with mock.patch("app.backend.data.auto_annotator.download_clap_checkpoint", fake_clap):
            job_id = e.manager.start_download("clap-music")["job_id"]
            e.manager._jobs[job_id]._thread.join(20)
        assert seen["during"] == 1_000_000, seen


def test_manager_download_without_keep_partial_is_removed_by_cancel():
    with Env() as e:
        the_job, target = run_job(e, False, lambda j: e.manager.cancel_job(j.job_id))
        assert the_job.status == "cancelled" and not target.exists()


# --- MLX models: one repo, shared files ---------------------------------------

def mlx_snapshot(e, *names):
    """Finished files in the HF cache layout: snapshot links pointing at blobs."""
    repo = e.manager._local_dir_for("sa3-mlx-small-music")
    (repo / "blobs").mkdir(parents=True, exist_ok=True)
    (repo / "snapshots/rev/MLX").mkdir(parents=True, exist_ok=True)
    for name in names:
        (repo / "blobs" / f"blob-{name}").write_bytes(b"x" * 100)
        link = repo / "snapshots/rev/MLX" / name
        if not link.is_symlink():
            link.symlink_to(f"../../../blobs/blob-{name}")
    return repo


def mlx_files(model_id):
    return mm._SA3_CATALOG[model_id]["files"]


def test_an_mlx_model_needs_all_its_files():
    with Env() as e:
        names = mlx_files("sa3-mlx-small-music")
        mlx_snapshot(e, *names[:-1])
        assert not e.manager.is_model_downloaded("sa3-mlx-small-music")
        mlx_snapshot(e, names[-1])
        assert e.manager.is_model_downloaded("sa3-mlx-small-music")
        assert not e.manager.is_model_downloaded("sa3-mlx-small-sfx")


def test_an_mlx_model_reports_what_its_siblings_already_brought():
    with Env() as e:
        music, sfx = mlx_files("sa3-mlx-small-music"), mlx_files("sa3-mlx-small-sfx")
        mlx_snapshot(e, *music)
        shared = set(music) & set(sfx)
        size = lambda name: e.manager._bundle_file("sa3-mlx-small-sfx", name).stat().st_size
        info = e.manager.get_model_info("sa3-mlx-small-sfx")
        assert not info["downloaded"]
        assert info["on_disk_bytes"] == sum(size(n) for n in shared)
        assert e.manager.get_model_info("sa3-medium")["on_disk_bytes"] == 0


def test_an_mlx_model_says_what_deleting_it_really_frees():
    with Env() as e:
        music, sfx = mlx_files("sa3-mlx-small-music"), mlx_files("sa3-mlx-small-sfx")
        mlx_snapshot(e, *music)
        assert e.manager.get_model_info("sa3-mlx-small-music")["delete_frees_bytes"] == 100 * len(music)
        mlx_snapshot(e, *sfx)
        assert e.manager.get_model_info("sa3-mlx-small-music")["delete_frees_bytes"] == 100 * len(set(music) - set(sfx))
        e.manager.delete_model("sa3-mlx-small-sfx")
        assert e.manager.get_model_info("sa3-mlx-small-music")["delete_frees_bytes"] == 100 * len(music)


def test_deleting_an_mlx_model_keeps_what_another_still_uses():
    with Env() as e:
        music, sfx = mlx_files("sa3-mlx-small-music"), mlx_files("sa3-mlx-small-sfx")
        repo = mlx_snapshot(e, *music, *sfx)
        assert e.manager.delete_model("sa3-mlx-small-music")
        assert e.manager.is_model_downloaded("sa3-mlx-small-sfx")
        assert not e.manager.is_model_downloaded("sa3-mlx-small-music")
        assert not (repo / "blobs/blob-dit_sm-music_f16.npz").exists()
        assert (repo / "blobs/blob-t5gemma_f16.npz").exists()


def test_deleting_the_last_mlx_model_frees_everything_it_used():
    with Env() as e:
        repo = mlx_snapshot(e, *mlx_files("sa3-mlx-small-music"))
        assert e.manager.delete_model("sa3-mlx-small-music")
        assert not [p for p in (repo / "blobs").iterdir()]


def test_cancelling_an_mlx_download_never_touches_an_installed_sibling():
    with Env() as e:
        music, sfx = mlx_files("sa3-mlx-small-music"), mlx_files("sa3-mlx-small-sfx")
        repo = mlx_snapshot(e, *music)

        def fake_snapshot(**_kwargs):
            (repo / "blobs/half.incomplete").write_bytes(b"x")
            mlx_snapshot(e, "dit_sm-sfx_f16.npz")
            e.manager.cancel_job(job_id)
            raise mm._DownloadCancelled()

        with mock.patch.object(mm, "snapshot_download", fake_snapshot):
            job_id = e.manager.start_download("sa3-mlx-small-sfx")["job_id"]
            e.manager._jobs[job_id]._thread.join(20)
        assert e.manager.get_job(job_id)["status"] == "cancelled"
        assert e.manager.is_model_downloaded("sa3-mlx-small-music"), "the sibling must survive"
        assert not (repo / "blobs/blob-dit_sm-sfx_f16.npz").exists() and not (repo / "blobs/half.incomplete").exists()


def test_mlx_downloads_ask_only_for_their_own_files_without_a_token():
    with Env() as e:
        seen = {}

        def fake_snapshot(**kwargs):
            seen.update(kwargs)
            mlx_snapshot(e, *mlx_files("sa3-mlx-medium"))
            return "x"

        with mock.patch.object(mm, "snapshot_download", fake_snapshot):
            job_id = e.manager.start_download("sa3-mlx-medium")["job_id"]
            e.manager._jobs[job_id]._thread.join(20)
        assert e.manager.get_job(job_id)["status"] == "complete"
        assert seen["token"] is False and seen["repo_id"] == "stabilityai/stable-audio-3-optimized"
        assert sorted(seen["allow_patterns"]) == sorted(f"MLX/{n}" for n in mlx_files("sa3-mlx-medium"))


def test_shared_files_count_once_in_the_storage_total():
    with Env() as e:
        mlx_snapshot(e, *mlx_files("sa3-mlx-small-music"), *mlx_files("sa3-mlx-small-sfx"))
        assert e.manager.get_storage_info()["total_used_bytes"] == 500  # five files, 100 bytes each


def test_mlx_models_show_only_on_apple_silicon():
    with Env() as e:
        ids = lambda: {c["id"] for c in e.manager.get_catalog()}
        with mock.patch.object(mm, "sys", SimpleNamespace(platform="linux")), mock.patch.dict(os.environ, {"FRAGMENTA_SHOW_MLX": "0"}):
            assert not [i for i in ids() if "mlx" in i]
        with mock.patch.object(mm, "sys", SimpleNamespace(platform="darwin")), mock.patch.dict(os.environ, {"FRAGMENTA_SHOW_MLX": "0"}), \
                mock.patch.object(mm.platform, "machine", return_value="arm64"):
            assert {"sa3-mlx-small-music", "sa3-mlx-small-sfx", "sa3-mlx-medium"} <= ids()


def test_files_stay_in_the_models_own_folder():
    """hf-hub 2.x's cache-wide blobs would survive deleting a model's folder."""
    with Env():
        assert hf_constants.HF_HUB_DISABLE_SHARED_BLOBS is True


def test_starter_pause_through_the_module():
    with Env() as e:
        running = mm._DownloadJob(job_id="r", model_id=STARTER, status="running")
        e.manager._jobs["r"] = running
        assert starter.pause(e.manager) == {"paused": ["r"]}
        assert running._cancel_flag.is_set() and running._pausing
        assert starter._load_state()["status"] == "paused"


def test_cancelling_a_paused_download_deletes_its_files():
    with Env() as e:
        target = e.manager._local_dir_for(STARTER)
        target.mkdir(parents=True)
        starter._save_state(status="paused")
        starter.cancel(e.manager)
        assert not target.exists() and e.status()["phase"] == "idle"


def test_cancelling_keeps_the_agreement():
    with Env() as e:
        e.accept()
        starter.cancel(e.manager)
        assert e.status()["terms_accepted"]


def test_cancel_cant_delete_a_finished_model():
    with Env() as e:
        e.install()
        starter.cancel(e.manager)
        assert e.manager.is_model_downloaded(STARTER)


# --- the Apple Silicon starter ---------------------------------------------------

MAC_STARTER = starter.APPLE_SILICON_STARTER_MODEL


def on_apple_silicon(mlx_installed=True):
    return mock.patch.multiple(starter, mlx_models_visible=lambda: True,
                               engine_available=lambda name: mlx_installed)


def test_apple_silicon_starts_with_the_mlx_model():
    with Env() as e, on_apple_silicon(), mock.patch.dict(os.environ, {"FRAGMENTA_SHOW_MLX": "1"}):
        s = e.status()
        assert s["show"] and s["model_id"] == MAC_STARTER and s["size_bytes"] == 1_920_000_000


def test_other_machines_keep_the_base_model():
    with Env() as e, mock.patch.object(starter, "mlx_models_visible", return_value=False):
        assert e.status()["model_id"] == STARTER


def test_apple_silicon_without_mlx_installed_falls_back_to_the_base_model():
    with Env() as e, on_apple_silicon(mlx_installed=False):
        assert e.status()["model_id"] == STARTER


def test_an_installed_mlx_model_counts_as_having_a_model():
    with Env() as e, on_apple_silicon(), mock.patch.dict(os.environ, {"FRAGMENTA_SHOW_MLX": "1"}):
        mlx_snapshot(e, *mlx_files("sa3-mlx-small-sfx"))
        s = e.status()
        assert s["installed"] and not s["show"]


def test_a_torch_model_on_apple_silicon_also_counts():
    with Env() as e, on_apple_silicon():
        e.install("sa3-small-music-base")
        assert not e.status()["show"]


def test_the_mac_card_counts_only_its_own_files():
    with Env() as e, on_apple_silicon(), mock.patch.dict(os.environ, {"FRAGMENTA_SHOW_MLX": "1"}):
        mlx_snapshot(e, "t5gemma_f16.npz", "dit_medium_f16.npz")  # the second is Medium's
        assert starter._downloaded_so_far(e.manager, MAC_STARTER) == 100


def test_cancelling_a_paused_mac_download_keeps_what_a_sibling_uses():
    with Env() as e, on_apple_silicon(), mock.patch.dict(os.environ, {"FRAGMENTA_SHOW_MLX": "1"}):
        repo = mlx_snapshot(e, *mlx_files("sa3-mlx-small-sfx"), "dit_sm-music_f16.npz")
        starter._save_state(status="paused")
        starter.cancel(e.manager)
        assert e.manager.is_model_downloaded("sa3-mlx-small-sfx"), "the sibling must survive"
        assert not list(repo.rglob("dit_sm-music_f16.npz"))


def test_a_lora_matches_its_mlx_build_only():
    from app.core.generation.models import lora_family
    assert lora_family("sa3-small-music-base") == lora_family("sa3-mlx-small-music")
    assert lora_family("sa3-medium-base") == lora_family("sa3-mlx-medium")
    assert lora_family("sa3-small-music-base") != lora_family("sa3-mlx-small-sfx")
    assert lora_family("sa3-small-music-base") != lora_family("sa3-mlx-medium")


# --- license texts --------------------------------------------------------------

def test_every_license_text_is_there():
    with Env():
        for license_id, info in starter.LICENSE_TEXTS.items():
            text = starter.license_text(license_id)
            assert text and len(text["text"]) > 500 and text["url"].startswith("https://"), license_id
            assert (ROOT / info.get("dir", "licenses") / info["file"]).exists()
    assert next(iter(starter.LICENSE_TEXTS)) == "fragmenta"   # the reader opens on Fragmenta's own terms


def test_texts_read_as_plain_text():
    """The reader prints text as it is, so no Markdown marks may reach it."""
    with Env():
        texts = {license_id: starter.license_text(license_id)["text"] for license_id in starter.LICENSE_TEXTS}
    assert texts["fragmenta"].startswith("Fragmenta Terms\n")
    assert "GNU Affero General Public License v3.0. You may use" in texts["fragmenta"]
    assert "Gemma 4 license (https://ai.google.dev/gemma/apache_2)" in texts["gemma"]
    for license_id, text in texts.items():
        for mark in ("](", "**"):
            assert mark not in text, (license_id, mark)
        assert not any(line.lstrip().startswith(("#", "* ")) for line in text.splitlines()), license_id


def test_only_listed_texts_can_be_read():
    for bad in ("../LICENSE", "../../etc/passwd", "community/../../x", ""):
        assert starter.license_text(bad) is None, bad


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")
