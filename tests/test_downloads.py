"""Model downloads: lifecycle, progress, and path safety.

No network: `snapshot_download`, the Hub API and the ModelScope REST calls
are all stubbed. What is under test is the task bookkeeping the UI polls and
the guards around writing into the user's model directory -- not
huggingface_hub, and not ModelScope.

The task machinery is shared: Hugging Face and ModelScope differ only in the
fetcher that moves the bytes, so everything below the fetcher is tested once.
"""

from __future__ import annotations

import threading
import time

import pytest
from bigrabbit.server import downloads as dl
from bigrabbit.server.downloads import (
    DownloadError,
    DownloadManager,
    HFFetcher,
    Task,
    _safe_dirname,
)


def _wait(predicate, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture(autouse=True)
def no_hub_listing(monkeypatch):
    """The Hub is not asked what a repo holds unless a test says what it would answer."""
    monkeypatch.setattr(HFFetcher, "_listing", lambda self, repo, token: None)


@pytest.fixture
def manager(tmp_path):
    return DownloadManager(tmp_path)


def rows(**sizes):
    return [{"name": name.replace("__", "/"), "size": size} for name, size in sizes.items()]


MLX_REPO = [{"name": "config.json", "size": 5}, {"name": "model.safetensors", "size": 100},
            {"name": "tokenizer.json", "size": 20}, {"name": "extra.gguf", "size": 900}]
GGUF_REPO = [{"name": "README.md", "size": 1}, {"name": "m-q2_k.gguf", "size": 30},
             {"name": "m-q4_k_m.gguf", "size": 40}, {"name": "m-q8_0.gguf", "size": 80},
             {"name": "m-fp16-00001-of-00002.gguf", "size": 99},
             {"name": "m-fp16-00002-of-00002.gguf", "size": 99},
             {"name": "mmproj-m-q4_k_m.gguf", "size": 9}]


# -- what a download takes -----------------------------------------------------


def test_an_mlx_repo_is_taken_whole_without_other_formats():
    plan = dl.plan_download("org/m", MLX_REPO)
    assert plan.kind == "mlx" and plan.size == 125
    assert [f["name"] for f in plan.files] == ["config.json", "model.safetensors", "tokenizer.json"]


def test_a_gguf_repo_gives_one_file_and_q4_k_m_unless_told():
    assert [f["name"] for f in dl.plan_download("org/m", GGUF_REPO).files] == ["m-q4_k_m.gguf"]
    for want in ("Q8_0", "q8_0", "m-q8_0.gguf"):
        plan = dl.plan_download("org/m", GGUF_REPO, want)
        assert plan.kind == "gguf" and [f["name"] for f in plan.files] == ["m-q8_0.gguf"]
    # The stray GGUF in an MLX repo can still be asked for by name.
    assert dl.plan_download("org/m", MLX_REPO, "extra.gguf").kind == "gguf"


@pytest.mark.parametrize("files,want,message", [
    ([{"name": "README.md", "size": 1}, {"name": "model.onnx", "size": 9}], None, "nothing in it br can serve"),
    ([{"name": "config.json", "size": 1}], None, "nothing in it br can serve"),
    (GGUF_REPO, "q3_k", "no GGUF file matching"),
    (GGUF_REPO, "fp16", "split across several files"),
    (GGUF_REPO, "q", "matches several files"),
    (GGUF_REPO[4:6], None, "split into parts"),
    ([{"name": "a-iq3_xs.gguf", "size": 1}, {"name": "a-iq2_m.gguf", "size": 1}], None, "name one as org/m:"),
])
def test_a_repo_with_nothing_to_serve_is_refused_with_the_reason(files, want, message):
    with pytest.raises(DownloadError, match=message):
        dl.plan_download("org/m", files, want)


def test_the_refusal_names_the_files_there_are():
    with pytest.raises(DownloadError, match=r"available: m-q2_k.gguf, m-q4_k_m.gguf, m-q8_0.gguf\)"):
        dl.plan_download("org/m", GGUF_REPO, "q3_k")


def test_a_colon_picks_the_quantization():
    assert dl.split_repo(" org/m:Q8_0 ") == ("org/m", "Q8_0")
    assert dl.split_repo("org/m") == ("org/m", None)
    assert dl.split_repo("org/m:") == ("org/m", None)


def test_a_gguf_download_lands_where_the_pool_looks(tmp_path, monkeypatch):
    from bigrabbit.engine import pool

    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs)
        for name in kwargs["allow_patterns"]:
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")
        return kwargs["local_dir"]

    nested = [{"name": "quants/m-q4_k_m.gguf", "size": 40}, {"name": "quants/m-q8_0.gguf", "size": 80}]
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(HFFetcher, "_listing", lambda self, repo, token: nested)
    manager = DownloadManager(tmp_path)
    task = manager.start("org/m-GGUF:q8_0")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "completed"), manager.get(task["task_id"])
    done = manager.get(task["task_id"])
    assert calls[0]["repo_id"] == "org/m-GGUF" and calls[0]["allow_patterns"] == ["quants/m-q8_0.gguf"]
    assert calls[0]["local_dir"] == str(tmp_path)
    assert done["total_size"] == 80 and done["local_dir"] == str(tmp_path / "m-q8_0.gguf")
    assert [(e.model_id, e.kind) for e in pool.discover(tmp_path)] == [("m-q8_0", "metal")]
    # The model list names it by its stem, and that is what a delete is given.
    assert manager.delete_model("m-q8_0") is True and not (tmp_path / "m-q8_0.gguf").exists()


def test_a_repo_with_nothing_to_serve_fails_before_anything_is_written(tmp_path, monkeypatch):
    def fake_snapshot(**kwargs):
        raise AssertionError("nothing should be fetched")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(HFFetcher, "_listing", lambda self, repo, token: [{"name": "README.md", "size": 1}])
    manager = DownloadManager(tmp_path)
    task = manager.start("org/notes")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "failed")
    assert "nothing in it br can serve" in manager.get(task["task_id"])["error"]
    assert list(tmp_path.iterdir()) == []


def test_an_mlx_model_this_build_cannot_run_is_refused_before_its_weights(tmp_path, monkeypatch):
    pytest.importorskip("mlx_lm")
    cache = tmp_path / "cache"
    cache.mkdir()
    fetched = []

    def fake_config(repo_id, filename, **kwargs):
        path = cache / f"{repo_id.split('/')[-1]}.json"  # the two downloads run at once
        path.write_text('{"model_type": "%s"}' % ("qwen3" if "good" in repo_id else "not_a_model"))
        return str(path)

    def fake_snapshot(**kwargs):
        fetched.append(kwargs["repo_id"])
        return kwargs["local_dir"]

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_config)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(HFFetcher, "_listing", lambda self, repo, token: MLX_REPO)
    manager = DownloadManager(tmp_path / "models")
    bad, good = manager.start("org/bad"), manager.start("org/good")
    assert _wait(lambda: manager.get(bad["task_id"])["status"] == "failed")
    assert "'not_a_model' is not one mlx-lm" in manager.get(bad["task_id"])["error"]
    assert _wait(lambda: manager.get(good["task_id"])["status"] == "completed")
    assert fetched == ["org/good"]


def test_only_a_known_unrunnable_type_is_a_reason():
    pytest.importorskip("mlx_lm")
    assert dl.unsupported_reason({"model_type": "qwen3"}) is None
    assert dl.unsupported_reason({}) is None
    assert "not one mlx-lm" in dl.unsupported_reason({"model_type": "whisper"})


# -- directory naming and path safety ----------------------------------------


@pytest.mark.parametrize("repo,expected", [
    ("org/Model-Name", "Model-Name"),
    ("Model", "Model"),
    ("org/sub/Deep", "Deep"),
    ("org/../../etc", "etc"),
    ("org/a b:c", "a-b-c"),
])
def test_repo_ids_become_safe_directory_names(repo, expected):
    """The repo id comes off the network and becomes a directory under the
    user's model root, so it is never joined verbatim."""
    assert _safe_dirname(repo) == expected


@pytest.mark.parametrize("repo", ["", "/", "..", "///"])
def test_undeivable_names_are_refused(repo):
    with pytest.raises(DownloadError):
        _safe_dirname(repo)


def test_delete_model_refuses_to_escape_the_model_directory(manager, tmp_path):
    outside = tmp_path.parent / "not-models"
    outside.mkdir(exist_ok=True)
    with pytest.raises(DownloadError):
        manager.delete_model("../not-models")
    with pytest.raises(DownloadError):
        manager.delete_model(".")
    assert outside.is_dir(), "the guard must not have deleted anything"


def test_delete_model_removes_a_real_directory(manager, tmp_path):
    (tmp_path / "victim").mkdir()
    assert manager.delete_model("victim") is True
    assert not (tmp_path / "victim").exists()
    assert manager.delete_model("victim") is False


# -- task lifecycle ----------------------------------------------------------


def test_start_requires_a_model_directory():
    with pytest.raises(DownloadError):
        DownloadManager(None).start("org/model")


def test_start_requires_a_repo_id(manager):
    with pytest.raises(DownloadError):
        manager.start("  ")


def test_a_download_runs_and_completes(manager, monkeypatch, tmp_path):
    started = threading.Event()

    def fake_snapshot(**kwargs):
        started.set()
        return kwargs["local_dir"]

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 1000)

    task = manager.start("org/model")
    assert task["status"] in ("pending", "downloading")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "completed")
    done = manager.get(task["task_id"])
    assert done["progress"] == 100.0
    assert done["total_size"] == 1000
    assert done["local_dir"] == str(tmp_path / "model")


def test_a_failed_download_reports_the_error_verbatim(manager, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr("huggingface_hub.snapshot_download", boom)
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)

    task = manager.start("org/model")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "failed")
    assert "401 unauthorized" in manager.get(task["task_id"])["error"]


def test_a_failure_does_not_take_down_the_manager(manager, monkeypatch):
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda **k: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    t1 = manager.start("org/a")
    assert _wait(lambda: manager.get(t1["task_id"])["status"] == "failed")
    # Still usable afterwards.
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **k: k["local_dir"])
    t2 = manager.start("org/b")
    assert _wait(lambda: manager.get(t2["task_id"])["status"] == "completed")


def test_the_same_repo_cannot_be_queued_twice(manager, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda **k: gate.wait(5) or k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    manager.start("org/model")
    with pytest.raises(DownloadError):
        manager.start("org/model")
    gate.set()


def test_cancelling_a_queued_task_takes_effect(manager, monkeypatch):
    """A task cancelled before its worker starts must still end cancelled --
    the flag alone would be checked too late."""
    gate = threading.Event()
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda **k: gate.wait(5) or k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    task = manager.start("org/model")
    assert manager.cancel(task["task_id"]) is True
    assert manager.get(task["task_id"])["status"] == "cancelled"
    gate.set()


def test_cancelling_a_finished_task_is_a_no_op(manager, monkeypatch):
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **k: k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    task = manager.start("org/model")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "completed")
    assert manager.cancel(task["task_id"]) is False


def test_retry_resets_progress_and_counts(manager, monkeypatch):
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda **k: (_ for _ in ()).throw(RuntimeError("nope")))
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    task = manager.start("org/model")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "failed")

    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **k: k["local_dir"])
    manager.retry(task["task_id"])
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "completed")
    after = manager.get(task["task_id"])
    assert after["retry_count"] == 1
    assert after["error"] == ""


def test_retry_reuses_the_token_the_task_was_started_with(tmp_path):
    """A per-request token (the web page's / the Mac app's) must survive a
    retry: the retry routes carry no token, and resubmitting with None turned
    a retry of a gated download into a 401 the first attempt never had."""

    class _Fetcher:
        def __init__(self):
            self.seen = []
            self.fail = True

        def fetch(self, task, token):
            self.seen.append(token)
            if self.fail:
                raise RuntimeError("nope")

    fetcher = _Fetcher()
    m = DownloadManager(tmp_path, fetcher=fetcher)
    task = m.start("org/model", token="hf_SECRET")
    assert _wait(lambda: m.get(task["task_id"])["status"] == "failed")

    fetcher.fail = False
    m.retry(task["task_id"])
    assert _wait(lambda: m.get(task["task_id"])["status"] == "completed")
    assert fetcher.seen == ["hf_SECRET", "hf_SECRET"]

    # A retry that brings its own token uses that one instead.
    m.retry(task["task_id"], token="hf_OTHER")
    assert _wait(lambda: m.get(task["task_id"])["status"] == "completed"
                 and len(fetcher.seen) == 3)
    assert fetcher.seen[-1] == "hf_OTHER"

    # The token is a secret: it is retained, never reported.
    for row in (m.get(task["task_id"]), *m.list()):
        assert "hf_SECRET" not in repr(row) and "hf_OTHER" not in repr(row)
        assert "token" not in " ".join(row)


def test_retrying_a_running_task_is_refused(manager, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda **k: gate.wait(5) or k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    task = manager.start("org/model")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "downloading")
    with pytest.raises(DownloadError):
        manager.retry(task["task_id"])
    gate.set()


def test_retry_refuses_while_a_cancelled_worker_is_still_running(manager, monkeypatch):
    """`cancel` marks the row cancelled before the worker has noticed. A
    retry in that window used to pass the status guard, hand the row a fresh
    cancel Event and submit a SECOND worker, so two workers wrote the same
    local_dir and the old one -- polling the new, unset Event -- finished
    the row as "completed"."""
    gate = threading.Event()
    runs: list[str] = []

    def fake_snapshot(**kwargs):
        runs.append(kwargs["local_dir"])
        gate.wait(5)
        return kwargs["local_dir"]

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    task = manager.start("org/model")
    tid = task["task_id"]
    assert _wait(lambda: manager.get(tid)["status"] == "downloading")
    assert manager.cancel(tid) is True
    with pytest.raises(DownloadError):
        manager.retry(tid)
    assert runs == [task["local_dir"]]

    gate.set()
    # Once the first worker has returned, a retry is a normal second run.
    assert _wait(lambda: manager.get(tid)["status"] != "downloading")

    def retry_ok():
        try:
            manager.retry(tid)
        except DownloadError:
            return False
        return True

    assert _wait(retry_ok)
    assert _wait(lambda: manager.get(tid)["status"] == "completed")
    assert runs == [task["local_dir"]] * 2
    assert manager.get(tid)["retry_count"] == 1


def test_retry_of_a_cancelled_queued_task_does_not_wait_for_the_pool(manager, monkeypatch):
    """A task cancelled before its worker ever started has no live worker to
    wait for: its queued future is dropped and the retry is immediate, even
    with every pool slot busy."""
    gate = threading.Event()
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda **k: gate.wait(5) or k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    busy = [manager.start(f"org/busy{i}") for i in range(manager.MAX_WORKERS)]
    assert _wait(lambda: all(
        manager.get(b["task_id"])["status"] == "downloading" for b in busy))
    queued = manager.start("org/queued")
    assert manager.cancel(queued["task_id"]) is True
    assert manager.retry(queued["task_id"])["status"] == "pending"
    gate.set()
    assert _wait(lambda: manager.get(queued["task_id"])["status"] == "completed")


def test_forget_drops_the_row_but_never_the_files(manager, monkeypatch, tmp_path):
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **k: k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    task = manager.start("org/model")
    assert _wait(lambda: manager.get(task["task_id"])["status"] == "completed")
    (tmp_path / "model").mkdir(exist_ok=True)

    assert manager.forget(task["task_id"]) is True
    assert manager.get(task["task_id"]) is None
    assert (tmp_path / "model").is_dir(), "dismissing a row must not delete weights"


def test_forgetting_a_running_task_is_refused(manager, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda **k: gate.wait(5) or k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    task = manager.start("org/model")
    with pytest.raises(DownloadError):
        manager.forget(task["task_id"])
    gate.set()


def test_a_finished_download_rescans_the_pool(tmp_path, monkeypatch):
    """This is the whole point of downloading into the model directory: the
    model becomes servable without restarting the server."""
    class _Pool:
        rescans = 0

        def rescan(self):
            type(self).rescans += 1

    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **k: k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    m = DownloadManager(tmp_path, pool=_Pool())
    task = m.start("org/model")
    assert _wait(lambda: m.get(task["task_id"])["status"] == "completed")
    assert _wait(lambda: _Pool.rescans == 1)


def test_a_rescan_failure_does_not_fail_the_download(tmp_path, monkeypatch):
    class _Pool:
        def rescan(self):
            raise OSError("model dir vanished")

    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **k: k["local_dir"])
    monkeypatch.setattr(HFFetcher, "_repo_size", lambda self, r, t: 0)
    m = DownloadManager(tmp_path, pool=_Pool())
    task = m.start("org/model")
    assert _wait(lambda: m.get(task["task_id"])["status"] == "completed")


# -- progress ----------------------------------------------------------------


def test_progress_is_reported_from_the_tqdm_hook():
    task = Task(task_id="t", repo_id="org/model", total_size=100)
    bar = dl._make_tqdm(task)(total=100, disable=True, unit="B", desc="Reconstructing (incomplete total...)")
    bar.update(25)
    assert task.downloaded_size == 25
    assert task.progress == 0.25


def test_bytes_are_counted_once_however_many_bars_report_them():
    """snapshot_download drives three bars of the hook's class: files, bytes received and
    bytes written. Adding them showed 100% at the halfway point; the written bar alone
    stood still for most of a file. Progress is the further along of the two byte bars."""
    task = Task(task_id="t", repo_id="org/model", total_size=100)
    cls = dl._make_tqdm(task)
    files = cls(total=3, disable=True, desc="Fetching 3 files")
    received = cls(total=100, disable=True, unit="B", desc="Downloading bytes")
    written = cls(total=100, disable=True, unit="B", desc="Reconstructing (incomplete total...)")
    for _ in range(4):
        received.update(10)
    assert task.downloaded_size == 40  # nothing written yet, and it still moves
    written.update(30)
    files.update(1)
    assert task.downloaded_size == 40
    written.update(30)  # what was already on disk counts though it was not received
    assert task.downloaded_size == 60 and task.to_dict()["progress"] == 60.0
    # Every bar still stops a cancelled download.
    task._cancel.set()
    with pytest.raises(dl._Cancelled):
        files.update(1)


def test_the_tqdm_hook_aborts_a_cancelled_download():
    """snapshot_download has no cancel handle; raising from the progress hook
    is the only way to stop it mid-file."""
    task = Task(task_id="t", repo_id="org/model", total_size=100)
    bar = dl._make_tqdm(task)(total=100, disable=True)
    task._cancel.set()
    with pytest.raises(dl._Cancelled):
        bar.update(1)


def test_progress_is_zero_when_the_total_is_unknown():
    """A repo whose size could not be read still downloads; it just reports
    0% until it finishes rather than dividing by zero."""
    task = Task(task_id="t", repo_id="org/model", total_size=0)
    task.downloaded_size = 500
    assert task.progress == 0.0
    task.status = "completed"
    assert task.progress == 1.0


def test_task_dict_carries_every_field_hftaskdto_requires():
    task = Task(task_id="t", repo_id="org/model")
    body = task.to_dict()
    for key in ("task_id", "repo_id", "status", "progress", "total_size",
                "downloaded_size", "error", "created_at", "started_at",
                "completed_at", "retry_count"):
        assert key in body, f"HFTaskDTO requires {key}"


# -- Hub index degrades rather than raising ----------------------------------


def test_hub_queries_return_empty_when_the_hub_is_unreachable(monkeypatch):
    class _Boom:
        def __init__(self, *a, **k):
            raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.HfApi", _Boom)
    hub = dl.HubIndex()
    assert hub.search("qwen") == []
    assert hub.recommended() == {"trending": [], "popular": []}
    assert hub.model_info("org/model") is None


# -- ModelScope --------------------------------------------------------------
#
# Implemented over the public REST API with urllib rather than the
# `modelscope` SDK. The network is stubbed here; what is under test is the
# listing/streaming logic and the path guard.


def test_ms_rejects_paths_that_escape_the_download_directory():
    """File paths come from a remote index, so they are validated rather than
    normalised -- a normalised traversal is still a file nobody asked for."""
    from bigrabbit.server.downloads import _ms_safe_relpath

    assert _ms_safe_relpath("model.safetensors") == "model.safetensors"
    assert _ms_safe_relpath("4-bit/model.safetensors") == "4-bit/model.safetensors"
    assert _ms_safe_relpath("./a/b.json") == "a/b.json"
    for bad in ("../escape", "a/../../escape", "/etc/passwd", "", ".."):
        with pytest.raises(DownloadError):
            _ms_safe_relpath(bad)


def test_ms_file_listing_keeps_blobs_and_drops_ignored_formats(monkeypatch):
    from bigrabbit.server.downloads import MSFetcher

    monkeypatch.setattr("bigrabbit.server.downloads._ms_json", lambda *a, **k: {
        "Data": {"Files": [
            {"Type": "blob", "Path": "model.safetensors", "Size": 100},
            {"Type": "blob", "Path": "model.gguf", "Size": 999},
            {"Type": "tree", "Path": "subdir", "Size": 0},
            {"Type": "blob", "Path": "config.json", "Size": 7},
        ]}
    })
    files = MSFetcher().files("org/model")
    assert [f["path"] for f in files] == ["model.safetensors", "config.json"]


def test_ms_takes_one_gguf_into_the_model_root(monkeypatch, tmp_path):
    import io

    from bigrabbit.server.downloads import DownloadManager, MSFetcher

    monkeypatch.setattr("bigrabbit.server.downloads._ms_json", lambda *a, **k: {
        "Data": {"Files": [{"Type": "blob", "Path": f["name"], "Size": f["size"]} for f in GGUF_REPO]}})

    class _Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    asked = []

    def fake_open(req, timeout=60):
        asked.append(req.full_url.split("FilePath=")[1])
        return _Resp(b"G" * 40)

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    m = DownloadManager(tmp_path, fetcher=MSFetcher())
    task = m.start("org/m-GGUF")
    assert _wait(lambda: m.get(task["task_id"])["status"] == "completed"), m.get(task["task_id"])
    assert asked == ["m-q4_k_m.gguf"]
    assert m.get(task["task_id"])["total_size"] == 40
    assert [p.name for p in tmp_path.iterdir()] == ["m-q4_k_m.gguf"]


def test_ms_download_streams_files_and_reports_progress(monkeypatch, tmp_path):
    import io

    from bigrabbit.server.downloads import DownloadManager, MSFetcher

    monkeypatch.setattr("bigrabbit.server.downloads._ms_json", lambda *a, **k: {
        "Data": {"Files": [
            {"Type": "blob", "Path": "config.json", "Size": 4},
            {"Type": "blob", "Path": "4-bit/weights.safetensors", "Size": 6},
        ]}
    })

    class _Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    payloads = {"config.json": b"{ok}", "4-bit/weights.safetensors": b"WEIGHT"}

    def fake_open(req, timeout=60):
        path = req.full_url.split("FilePath=")[1]
        import urllib.parse
        return _Resp(payloads[urllib.parse.unquote(path)])

    monkeypatch.setattr("urllib.request.urlopen", fake_open)

    m = DownloadManager(tmp_path, fetcher=MSFetcher())
    task = m.start("org/model")
    assert _wait(lambda: m.get(task["task_id"])["status"] == "completed"), m.get(task["task_id"])
    done = m.get(task["task_id"])
    assert done["total_size"] == 10
    assert done["downloaded_size"] == 10
    # Nested paths are preserved, so a `4-bit/` layout stays servable.
    assert (tmp_path / "model" / "4-bit" / "weights.safetensors").read_bytes() == b"WEIGHT"
    # No .part files survive a successful run.
    assert not list((tmp_path / "model").rglob("*.part"))


def test_ms_index_degrades_to_empty_when_unreachable(monkeypatch):
    from bigrabbit.server.downloads import ModelScopeIndex

    def boom(*a, **k):
        raise OSError("blocked")

    monkeypatch.setattr("bigrabbit.server.downloads._ms_json", boom)
    idx = ModelScopeIndex()
    assert idx.search("qwen") == []
    assert idx.recommended() == {"trending": [], "popular": []}
    assert idx.model_info("org/model") is None


def test_ms_recommended_does_not_relabel_popular_as_trending(monkeypatch):
    """ModelScope exposes no trending ranking. An empty list is honest; the
    popular list under a second name is not."""
    from bigrabbit.server.downloads import ModelScopeIndex

    monkeypatch.setattr("bigrabbit.server.downloads._ms_json", lambda *a, **k: {
        "Data": {"Model": {"Models": [{"Path": "org", "Name": "m", "Downloads": 5}]}}
    })
    rec = ModelScopeIndex().recommended()
    assert rec["trending"] == []
    assert [m["repo_id"] for m in rec["popular"]] == ["org/m"]


def test_search_finds_both_formats_and_model_info_says_what_a_download_takes(monkeypatch):
    import types

    from bigrabbit.server.downloads import HubIndex

    def model(name, downloads):
        return types.SimpleNamespace(id=name, downloads=downloads, likes=0)

    class Api:
        def list_models(self, search=None, filter=None, sort=None, limit=None):
            return {"mlx": [model("a/mlx", 5), model("a/both", 9)],
                    "gguf": [model("a/gguf", 7), model("a/both", 9)]}[filter]

        def model_info(self, repo_id, files_metadata=False):
            files = {"a/gguf": GGUF_REPO, "a/mlx": MLX_REPO, "a/none": [{"name": "README.md", "size": 1}],
                     "a/lora": [*MLX_REPO, {"name": "adapter_config.json", "size": 3}]}
            return types.SimpleNamespace(id=repo_id, siblings=[
                types.SimpleNamespace(rfilename=f["name"], size=f["size"]) for f in files[repo_id]])

    monkeypatch.setattr(HubIndex, "_api", lambda self: Api())
    monkeypatch.setattr(HubIndex, "_readme", lambda self, repo: dl._card_body("---\nlicense: mit\n---\n# Title\nBody"))
    hub = HubIndex()
    assert [(r["repo_id"], r["format"]) for r in hub.search("a")] == [
        ("a/both", "mlx"), ("a/gguf", "gguf"), ("a/mlx", "mlx")]
    info = hub.model_info("a/gguf")
    assert (info["format"], info["size"], info["download_files"]) == ("gguf", 40, ["m-q4_k_m.gguf"])
    assert hub.model_info("a/mlx")["format"] == "mlx" and hub.model_info("a/mlx")["size"] == 125
    assert "nothing in it br can serve" in hub.model_info("a/none")["unavailable"]
    # The card sheet in the Mac app cannot decode a reply without `model_card`.
    assert info["model_card"] == "# Title\nBody" and info["files"][1]["size_formatted"] == "30 B"
    assert info["is_adapter"] is False and hub.model_info("a/lora")["is_adapter"] is True


def test_a_task_reports_its_progress_as_a_percentage():
    """The Mac app prints `Int(progress)%` and draws `progress / 100`; the dashboard appends
    "%" as well. The 0-1 ratio made a download read 0% until it finished at 1%."""
    task = Task(task_id="t", repo_id="org/model", total_size=400, downloaded_size=100)
    assert task.to_dict()["progress"] == 25.0
    task.downloaded_size = 999  # a resumed file can report more than the listing said
    assert task.to_dict()["progress"] == 100.0
    assert Task(task_id="t", repo_id="org/model").to_dict()["progress"] == 0.0
