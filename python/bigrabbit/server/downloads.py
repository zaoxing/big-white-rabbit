"""Hugging Face model downloads, as background tasks the UI can watch.

Downloads land DIRECTLY in the serving model directory
(`<model_dir>/<repo-name>`), not in the Hub cache. That is the whole point:
`ModelPool.discover()` walks that directory, so a finished download plus a
`POST /admin/api/reload` makes the model servable without a restart. Pulling
into the shared cache would leave the pool unable to see it.

Progress and cancellation
-------------------------
`snapshot_download` is a blocking call with no cancel handle, so both ride on
the one hook it does expose: `tqdm_class`. Each file gets a progress bar; the
subclass below folds every byte delta into the task and, on each update,
checks whether the task was cancelled and raises if so. That unwinds the
download from the inside, which is the only way to stop it mid-file.

The total is taken from the repo's file metadata up front rather than
accumulated from the bars, because bars appear one file at a time and a
percentage that rebases every file is worse than none.

What gets fetched
-----------------
The pool serves two shapes (engine/pool.py): a directory with `config.json`
(MLX) and a `.gguf` file directly in the model directory (Metal). A repo's
file listing decides which one a download is (`plan_download`): an MLX repo is
taken whole, minus other formats; from a GGUF repo, which usually holds one
file per quantization, exactly one file is taken and put where the pool looks.
`org/repo:Q8_0` picks the quantization. A repo with neither is refused before
anything is written, and so is an MLX model of a type this build's mlx-lm
cannot run: the alternative is a download that "completes" into something that
never appears in the model list.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Weights only. A repo often carries ONNX/GGUF/TF copies of the same model,
# and pulling all of them can triple a download the user did not ask for.
DEFAULT_IGNORE = (
    "*.onnx", "*.onnx_data", "*.gguf", "*.h5", "*.msgpack", "*.tflite",
    "*.pth", "*.bin.index.fp32.json", "original/*", "onnx/*", "coreml/*",
)


# Tried in this order when a GGUF repo is asked for without a quantization.
# Q4_K_M first: it is what the 30B was tuned on (README: Q8_0 fits and decodes
# 34% slower).
GGUF_PREFERENCE = ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q4_0", "Q6_K", "Q8_0")
_GGUF_SHARD = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


class DownloadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Plan:
    """What one download fetches: `files` are the listing's {"name", "size"} rows."""

    kind: str  # "mlx": the repo into its own directory | "gguf": one file into the model root
    files: list[dict[str, Any]]

    @property
    def size(self) -> int:
        return sum(int(f.get("size") or 0) for f in self.files)


def split_repo(target: str) -> tuple[str, str | None]:
    """`org/repo:Q4_K_M` -> (`org/repo`, `Q4_K_M`); the part after the colon picks a GGUF file."""
    repo, _, want = (target or "").strip().partition(":")
    return repo.strip(), want.strip() or None


def plan_download(repo_id: str, files: list[dict[str, Any]], want: str | None = None) -> Plan:
    """Decide what to fetch from a repo's listing. DownloadError if the pool could serve nothing."""
    names = [f["name"] for f in files]
    is_mlx = any(n.split("/")[-1] == "config.json" for n in names) and any(
        n.endswith((".safetensors", ".npz")) for n in names)
    if is_mlx and not want:
        return Plan("mlx", [f for f in files if not _ignored(f["name"])])
    # A vision projector is a GGUF file and not a model.
    ggufs = [f for f in files if f["name"].lower().endswith(".gguf")
             and "mmproj" not in f["name"].lower()]
    whole = [f for f in ggufs if not _GGUF_SHARD.search(f["name"])]
    if want:
        key = want.lower()
        picks = [f for f in ggufs if f["name"].split("/")[-1].lower() == key] or [
            f for f in whole if key in f["name"].lower()]
        if not picks and any(key in f["name"].lower() for f in ggufs):
            raise DownloadError(
                f"{repo_id}: {want} is split across several files, which br cannot load; "
                f"pick a single-file quantization{_choices(whole)}")
        if not picks:
            raise DownloadError(f"{repo_id} has no GGUF file matching {want!r}{_choices(whole)}")
        if len(picks) > 1:
            raise DownloadError(f"{repo_id}: {want!r} matches several files{_choices(picks)}")
        return Plan("gguf", picks)
    if not ggufs:
        raise DownloadError(
            f"{repo_id} has neither MLX weights (config.json with safetensors) nor a GGUF "
            "file, so there is nothing in it br can serve")
    if not whole:
        raise DownloadError(
            f"{repo_id} only has GGUF files split into parts, which br cannot load")
    if len(whole) == 1:
        return Plan("gguf", whole)
    for quant in GGUF_PREFERENCE:
        picks = [f for f in whole if quant.lower() in f["name"].lower()]
        if len(picks) == 1:
            return Plan("gguf", picks)
    raise DownloadError(
        f"{repo_id} has several GGUF files and none is a usual default; name one as "
        f"{repo_id}:<quantization>{_choices(whole)}")


def _choices(files: list[dict[str, Any]]) -> str:
    if not files:
        return ""
    names = sorted(f["name"].split("/")[-1] for f in files)
    return " (available: " + ", ".join(names[:12]) + (", ..." if len(names) > 12 else "") + ")"


def unsupported_reason(config: dict[str, Any]) -> str | None:
    """Why this build cannot run the MLX model with this `config.json`, or None if it can.

    None too when mlx-lm is not installed: nothing can be said, and the download is not
    this function's to block.
    """
    model_type = config.get("model_type")
    try:
        import mlx_lm
    except ImportError:
        return None
    if not isinstance(model_type, str) or not model_type:
        return None
    from ..engine import mlx_qwen4

    if model_type == mlx_qwen4.MODEL_TYPE and not mlx_qwen4.register():
        return ("Qwen4 needs an mlx-lm newer than the installed "
                f"{getattr(mlx_lm, '__version__', '?')} (README, Qwen4)")
    try:
        from mlx_lm.models import MODEL_REMAPPING as remap
    except ImportError:
        from mlx_lm.utils import MODEL_REMAPPING as remap
    module = remap.get(model_type, model_type)
    if importlib.util.find_spec(f"mlx_lm.models.{module}") is None:
        return (f"model type {model_type!r} is not one mlx-lm "
                f"{getattr(mlx_lm, '__version__', '?')} can run")
    return None


class _Cancelled(RuntimeError):
    """Raised inside the progress hook to unwind a running download."""


@dataclass
class Task:
    task_id: str
    repo_id: str
    status: str = "pending"        # pending|downloading|completed|failed|cancelled
    total_size: int = 0
    downloaded_size: int = 0
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    completed_at: float = 0.0
    retry_count: int = 0
    local_dir: str = ""
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    # The worker future for the current attempt. `retry` consults it: a
    # cancelled row whose worker has not yet returned still has a thread
    # writing into local_dir, and a second worker alongside it would race.
    _worker: Future | None = field(default=None, repr=False)
    # The token the task was started with, kept so a retry can use it. A
    # SECRET: private, out of repr, and never part of to_dict -- the retry
    # routes carry no token of their own, and resubmitting with None turned
    # a retry of a gated download into a 401 the first attempt never had.
    _token: str | None = field(default=None, repr=False)

    @property
    def repo(self) -> str:
        """The repo to fetch from: `repo_id` without a `:quantization`."""
        return split_repo(self.repo_id)[0]

    @property
    def want(self) -> str | None:
        return split_repo(self.repo_id)[1]

    @property
    def progress(self) -> float:
        if self.status == "completed":
            return 1.0
        if self.total_size <= 0:
            return 0.0
        return min(1.0, self.downloaded_size / self.total_size)

    def to_dict(self) -> dict[str, Any]:
        # Field names and types match HFTaskDTO exactly; every one of them is
        # non-optional there, so none may be omitted.
        return {
            "task_id": self.task_id,
            "repo_id": self.repo_id,
            "status": self.status,
            # A percentage, which is what both clients print and draw: the app's
            # row read "0%" for a whole download when this was the 0-1 ratio.
            "progress": round(self.progress * 100, 1),
            "total_size": self.total_size,
            "downloaded_size": self.downloaded_size,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "retry_count": self.retry_count,
            "local_dir": self.local_dir,
        }


def _safe_dirname(repo_id: str) -> str:
    """`org/Model-Name` -> `Model-Name`, with anything path-ish removed.

    The repo id comes from the network and becomes a directory under the
    user's model root, so it is not joined verbatim: a crafted id must not
    be able to write outside the model directory.
    """
    name = repo_id.rstrip("/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._-]", "-", name).lstrip(".-")
    if not name:
        raise DownloadError(f"cannot derive a directory name from {repo_id!r}")
    return name


class DownloadManager:
    """Runs and tracks Hub downloads into the serving model directory."""

    #: Concurrent downloads. Two saturate a home connection; more mostly
    #: means every one of them finishes later.
    MAX_WORKERS = 2

    def __init__(
        self,
        model_dir: str | Path | None,
        *,
        endpoint: str | None = None,
        pool: Any = None,
        fetcher: Any = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.endpoint = endpoint or None
        self._pool = pool
        # The fetcher is what makes this class source-agnostic: Hugging Face
        # and ModelScope differ only in how bytes arrive, not in how a task
        # is tracked, cancelled, retried or guarded against path traversal.
        self._fetcher = fetcher or HFFetcher(endpoint=self.endpoint)
        self._tasks: dict[str, Task] = {}
        self._lock = threading.RLock()
        self._pool_exec = ThreadPoolExecutor(
            max_workers=self.MAX_WORKERS, thread_name_prefix="br-download"
        )

    # -- inspection --------------------------------------------------------

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
            return [t.to_dict() for t in tasks]

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            t = self._tasks.get(task_id)
            return t.to_dict() if t else None

    # -- lifecycle ---------------------------------------------------------

    def start(self, repo_id: str, *, token: str | None = None) -> dict[str, Any]:
        if self.model_dir is None:
            raise DownloadError(
                "this server was started without a model directory, so there "
                "is nowhere to download to"
            )
        repo_id = (repo_id or "").strip()
        if not split_repo(repo_id)[0]:
            raise DownloadError("repo_id is required")
        with self._lock:
            for t in self._tasks.values():
                if t.repo_id == repo_id and t.status in ("pending", "downloading"):
                    raise DownloadError(f"{repo_id} is already downloading")
            task = Task(
                task_id=uuid.uuid4().hex[:12],
                repo_id=repo_id,
                # Where an MLX repo goes. A GGUF file goes beside it, in the
                # model root; the fetcher corrects this once it knows which.
                local_dir=str(self.model_dir / _safe_dirname(split_repo(repo_id)[0])),
                _token=token or None,
            )
            self._tasks[task.task_id] = task
            # Snapshot INSIDE the lock and before submitting: the worker can
            # finish before this method returns, and a start() that reported
            # "completed" would make the caller skip the progress row it is
            # supposed to render.
            queued = task.to_dict()
            task._worker = self._pool_exec.submit(self._run, task.task_id, token)
        return queued

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None or t.status not in ("pending", "downloading"):
                return False
            t._cancel.set()
            # Marked here rather than in the worker so a cancel of a task
            # still queued (never started) takes effect at all.
            t.status = "cancelled"
            t.completed_at = time.time()
            return True

    def retry(self, task_id: str, *, token: str | None = None) -> dict[str, Any]:
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                raise DownloadError(f"unknown task {task_id!r}")
            if t.status in ("pending", "downloading"):
                raise DownloadError("task is still running")
            # `cancel` marks the row before the worker notices, so a
            # "cancelled" status does not mean the worker has returned. A
            # queued future is dropped here (cancel() succeeds on one that
            # never started); a running one cannot be, and a second worker
            # beside it would write the same local_dir and race the
            # cancel Event this method is about to replace.
            if (t._worker is not None and not t._worker.cancel()
                    and not t._worker.done()):
                raise DownloadError("task is still stopping; retry in a moment")
            t.status = "pending"
            t.error = ""
            t.downloaded_size = 0
            t.completed_at = 0.0
            t.retry_count += 1
            t._cancel = threading.Event()
            # A new token replaces the retained one; none keeps it.
            if token:
                t._token = token
            t._worker = self._pool_exec.submit(self._run, task_id, t._token)
        return self.get(task_id) or {}

    def forget(self, task_id: str) -> bool:
        """Drop a finished task from the list. Never touches downloaded files."""
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                return False
            if t.status in ("pending", "downloading"):
                raise DownloadError("cancel the task before removing it")
            del self._tasks[task_id]
            return True

    def delete_model(self, name: str) -> bool:
        """Remove a downloaded model directory from the model root."""
        import shutil

        if self.model_dir is None:
            raise DownloadError("no model directory")
        root = self.model_dir.resolve()
        target = (root / name).resolve()
        # `name` arrives from a URL path. Refuse anything that escapes the
        # model root, and refuse the root itself.
        if target == root or root not in target.parents:
            raise DownloadError(f"{name!r} is not inside the model directory")
        # A Metal model is listed by its file's stem (engine/pool.py).
        gguf = target.with_name(target.name + ".gguf")
        if not target.is_dir() and target.parent == root and gguf.is_file():
            gguf.unlink()
            return True
        if not target.is_dir():
            return False
        shutil.rmtree(target)
        return True

    # -- worker ------------------------------------------------------------

    def _run(self, task_id: str, token: str | None) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task._cancel.is_set():
                return
            task.status = "downloading"
            task.started_at = time.time()

        try:
            self._fetcher.fetch(task, token)
        except _Cancelled:
            with self._lock:
                task.status = "cancelled"
                task.completed_at = time.time()
            return
        except Exception as exc:  # noqa: BLE001 - any Hub or disk failure is
            # the user's to see verbatim: auth, quota, network, bad repo id.
            # A download thread must never take the server down with it.
            with self._lock:
                task.status = "failed"
                task.error = f"{type(exc).__name__}: {exc}"
                task.completed_at = time.time()
            return

        with self._lock:
            task.status = "completed"
            task.downloaded_size = task.total_size or task.downloaded_size
            task.completed_at = time.time()
        # Make it servable without a restart. Best-effort: a rescan failure
        # must not turn a finished download into a failed one.
        try:
            if self._pool is not None:
                self._pool.rescan()
        except Exception:  # noqa: BLE001 - reported by /admin/api/models being stale
            pass

class HFFetcher:
    """Hugging Face, via huggingface_hub.

    Progress and cancellation ride `tqdm_class` because `snapshot_download`
    exposes no other hook -- see the module docstring.
    """

    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = endpoint or None

    def fetch(self, task: Task, token: str | None) -> None:
        from huggingface_hub import snapshot_download

        common = {"repo_id": task.repo, "token": token or None, "endpoint": self.endpoint,
                  "tqdm_class": _make_tqdm(task)}
        files = self._listing(task.repo, token)
        if files is None:
            # No listing (offline, or a Hub error the download will state better): fetch
            # as an MLX repo and let snapshot_download raise what is wrong.
            task.total_size = self._repo_size(task.repo, token)
            snapshot_download(local_dir=task.local_dir, ignore_patterns=list(DEFAULT_IGNORE), **common)
            return
        plan = plan_download(task.repo, files, task.want)
        task.total_size = plan.size
        if plan.kind == "mlx":
            self._check_runnable(task.repo, files, token)
            snapshot_download(local_dir=task.local_dir, ignore_patterns=list(DEFAULT_IGNORE), **common)
            return
        name = plan.files[0]["name"]
        root = Path(task.local_dir).parent
        task.local_dir = str(root / _safe_gguf_name(name))
        snapshot_download(local_dir=str(root), allow_patterns=[name], **common)
        fetched = root / _ms_safe_relpath(name)
        if fetched != Path(task.local_dir) and fetched.is_file():
            fetched.replace(task.local_dir)

    def _listing(self, repo_id: str, token: str | None) -> list[dict[str, Any]] | None:
        """The repo's files as {"name", "size"}, or None if the Hub would not say."""
        try:
            from huggingface_hub import HfApi

            info = HfApi(endpoint=self.endpoint, token=token or None).model_info(
                repo_id, files_metadata=True)
        except Exception as exc:  # noqa: BLE001 - see fetch()
            logger.info("hub listing for %s failed: %s", repo_id, exc)
            return None
        return _sibling_rows(info)

    def _check_runnable(self, repo_id: str, files: list[dict[str, Any]], token: str | None) -> None:
        """Refuse an MLX model this build cannot run, before its weights are fetched."""
        from huggingface_hub import hf_hub_download

        configs = sorted((f["name"] for f in files if f["name"].split("/")[-1] == "config.json"),
                         key=lambda n: n.count("/"))
        try:
            # Into the Hub cache, not the model directory: a directory holding only a
            # config.json would be listed as a model.
            path = hf_hub_download(repo_id, configs[0], token=token or None, endpoint=self.endpoint)
            config = json.loads(Path(path).read_text())
        except Exception as exc:  # noqa: BLE001 - not knowing is no reason to refuse
            logger.info("could not read %s's config.json before downloading: %s", repo_id, exc)
            return
        if reason := unsupported_reason(config):
            raise DownloadError(f"{repo_id}: {reason}")

    def _repo_size(self, repo_id: str, token: str | None) -> int:
        """Total bytes of the files this download will actually fetch."""
        try:
            from huggingface_hub import HfApi

            api = HfApi(endpoint=self.endpoint, token=token or None)
            info = api.model_info(repo_id, files_metadata=True)
            return sum(
                int(getattr(f, "size", 0) or 0)
                for f in (getattr(info, "siblings", None) or [])
                if not _ignored(getattr(f, "rfilename", ""))
            )
        except Exception as exc:  # noqa: BLE001 - the size is a nicety; a
            # download with an unknown total still runs, it just reports 0%
            # until it finishes rather than failing before it starts.
            logger.info("hub size probe for %s failed: %s", repo_id, exc)
            return 0


# -- ModelScope --------------------------------------------------------------
#
# Implemented against the public REST API with urllib rather than the
# `modelscope` SDK: the SDK is a large dependency (it pulls its own
# datasets/训练 stack) for three GET requests, and adding it would bloat the
# macOS bundle for a feature most users never touch.

MS_BASE = "https://modelscope.cn/api/v1"


def _ms_json(url: str, token: str | None = None, *, method: str = "GET",
             body: bytes | None = None, timeout: int = 30) -> Any:
    import urllib.request

    headers = {"User-Agent": "br", "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _ms_safe_relpath(path: str) -> str:
    """A repo-relative file path that cannot escape the download directory.

    The path comes from a remote index, so it is validated rather than
    trusted: absolute paths and any `..` segment are refused outright rather
    than normalised, because a normalised traversal is still a file the
    caller did not ask for.
    """
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or path.startswith("/") or any(p == ".." for p in parts):
        raise DownloadError(f"unsafe path in repo listing: {path!r}")
    return "/".join(parts)


class MSFetcher:
    """ModelScope, over the REST API.

    Unlike the Hub path this streams each file itself, which means progress
    is exact and a cancel takes effect within one 1 MiB chunk instead of one
    file.
    """

    CHUNK = 1 << 20

    def __init__(self, base: str | None = None) -> None:
        self.base = (base or MS_BASE).rstrip("/")

    def listing(self, repo_id: str, token: str | None = None) -> list[dict[str, Any]]:
        """Every file of the repo as {"name", "size"}."""
        url = f"{self.base}/models/{repo_id}/repo/files?Revision=master"
        data = _ms_json(url, token) or {}
        return [
            {"name": path, "size": int(f.get("Size") or 0)}
            for f in ((data.get("Data") or {}).get("Files") or [])
            if f.get("Type") == "blob" and (path := f.get("Path") or f.get("Name") or "")
        ]

    def files(self, repo_id: str, token: str | None = None) -> list[dict[str, Any]]:
        """The files an MLX download of the repo takes, as {"path", "size"}."""
        return [{"path": f["name"], "size": f["size"]}
                for f in self.listing(repo_id, token) if not _ignored(f["name"])]

    def fetch(self, task: Task, token: str | None) -> None:
        import urllib.request

        listing = self.listing(task.repo, token)
        if not listing:
            raise DownloadError(f"{task.repo} lists no downloadable files")
        plan = plan_download(task.repo, listing, task.want)
        task.total_size = plan.size
        root = Path(task.local_dir)
        headers = {"User-Agent": "br"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        def address(rel: str) -> str:
            return (f"{self.base}/models/{task.repo}/repo"
                    f"?Revision=master&FilePath={urllib.parse.quote(rel)}")

        if plan.kind == "gguf":
            root = root.parent
            task.local_dir = str(root / _safe_gguf_name(plan.files[0]["name"]))
        else:
            configs = sorted((f["name"] for f in plan.files if f["name"].split("/")[-1] == "config.json"),
                             key=lambda n: n.count("/"))
            try:
                req = urllib.request.Request(address(_ms_safe_relpath(configs[0])), headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    config = json.loads(resp.read())
            except Exception as exc:  # noqa: BLE001 - not knowing is no reason to refuse
                logger.info("could not read %s's config.json before downloading: %s", task.repo, exc)
                config = {}
            if reason := unsupported_reason(config):
                raise DownloadError(f"{task.repo}: {reason}")

        for entry in plan.files:
            if task._cancel.is_set():
                raise _Cancelled(task.task_id)
            rel = _ms_safe_relpath(entry["name"])
            dest = Path(task.local_dir) if plan.kind == "gguf" else root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = address(rel)
            req = urllib.request.Request(url, headers=headers)
            # Written to a temp name and renamed, so an interrupted file is
            # never left looking complete to the model loader.
            part = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as fh:
                while True:
                    if task._cancel.is_set():
                        part.unlink(missing_ok=True)
                        raise _Cancelled(task.task_id)
                    chunk = resp.read(self.CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
                    task.downloaded_size += len(chunk)
            part.replace(dest)


class ModelScopeIndex:
    """Browse surfaces for ModelScope. Degrades to empty, like HubIndex."""

    def __init__(self, base: str | None = None, token: str | None = None) -> None:
        self.base = (base or MS_BASE).rstrip("/")
        self.token = token or None

    def _row(self, m: dict[str, Any]) -> dict[str, Any]:
        repo = f"{m.get('Path', '')}/{m.get('Name', '')}".strip("/")
        return {
            "repo_id": repo,
            "name": m.get("Name"),
            "downloads": m.get("Downloads"),
            "likes": m.get("Stars"),
            "trending_score": None,
            "size": None,
            "size_formatted": None,
            "params": None,
            "params_formatted": None,
        }

    def _query(self, name: str, limit: int) -> list[dict[str, Any]]:
        body = json.dumps({
            "PageSize": limit, "PageNumber": 1, "SortBy": "Default",
            "Target": "", "SingleCriterion": [], "Name": name,
        }).encode()
        data = _ms_json(f"{self.base}/dolphin/models", self.token,
                        method="PUT", body=body) or {}
        models = ((data.get("Data") or {}).get("Model") or {}).get("Models") or []
        return [self._row(m) for m in models]

    def search(self, query: str, limit: int = 30) -> list[dict[str, Any]]:
        try:
            # MLX is appended because br cannot serve the rest, and
            # ModelScope has no library filter to say so structurally.
            return self._query(f"{query} mlx".strip(), limit)
        except Exception as exc:  # noqa: BLE001 - offline or blocked: empty,
            # but logged, so a wrong request shape is visible rather than
            # reading as "ModelScope returned nothing".
            logger.warning("modelscope search failed: %s: %s", type(exc).__name__, exc)
            return []

    def recommended(self, limit: int = 20) -> dict[str, list[dict[str, Any]]]:
        try:
            popular = self._query("mlx", limit)
        except Exception as exc:  # noqa: BLE001 - see search()
            logger.warning("modelscope recommended failed: %s", exc)
            popular = []
        # The API exposes no trending ranking, so that list stays empty
        # rather than being filled with the popular one relabelled.
        return {"trending": [], "popular": popular}

    def model_info(self, repo_id: str) -> dict[str, Any] | None:
        try:
            data = _ms_json(f"{self.base}/models/{repo_id}", self.token) or {}
            info = data.get("Data") or {}
            files = MSFetcher(self.base).files(repo_id, self.token)
        except Exception as exc:  # noqa: BLE001 - unknown repo reads as absent
            logger.info("modelscope model_info(%s) failed: %s", repo_id, exc)
            return None
        total = sum(f["size"] for f in files)
        return {
            "repo_id": repo_id,
            "name": info.get("Name") or repo_id.rsplit("/", maxsplit=1)[-1],
            "downloads": info.get("Downloads"),
            "likes": info.get("Stars"),
            "size": total,
            "size_formatted": _human(total),
            "files": _card_files([{"name": f["path"], "size": f["size"]} for f in files]),
            "gated": False,
            "tags": list(info.get("Tags") or []),
            "model_card": self._readme(repo_id),
            "pipeline_tag": None,
            "params_formatted": None,
        }

    def _readme(self, repo_id: str) -> str:
        import urllib.parse
        import urllib.request

        url = f"{self.base}/models/{repo_id}/repo?Revision=master&FilePath={urllib.parse.quote('README.md')}"
        headers = {"User-Agent": "br", **({"Authorization": f"Bearer {self.token}"} if self.token else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as r:
                return _card_body(r.read(_CARD_BYTES).decode("utf-8", "replace"))
        except Exception as exc:  # noqa: BLE001 - a repo without a README still has a card page
            logger.info("modelscope README for %s failed: %s", repo_id, exc)
            return ""


# A README is read up to this size: the card sheet shows prose, not a dataset dump.
_CARD_BYTES = 512 * 1024


def _card_body(text: str) -> str:
    """A README without the YAML metadata block Hub repos start with."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip("\n")
    return text


def _card_files(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**f, "size_formatted": _human(f["size"])} for f in files]


def _safe_gguf_name(path: str) -> str:
    """The file name a GGUF from a repo listing gets in the model root."""
    name = re.sub(r"[^A-Za-z0-9._-]", "-", path.replace("\\", "/").split("/")[-1]).lstrip(".-")
    if not name.lower().endswith(".gguf") or len(name) <= len(".gguf"):
        raise DownloadError(f"cannot derive a file name from {path!r}")
    return name


def _sibling_rows(info: Any) -> list[dict[str, Any]]:
    return [{"name": f.rfilename, "size": int(getattr(f, "size", 0) or 0)}
            for f in (getattr(info, "siblings", None) or [])]


def _ignored(filename: str) -> bool:
    from fnmatch import fnmatch

    return any(fnmatch(filename, pat) for pat in DEFAULT_IGNORE)


def _make_tqdm(task: Task) -> type:
    """A tqdm subclass that reports into `task` and honours its cancel flag."""
    try:
        from tqdm.auto import tqdm as _base
    except ImportError:  # pragma: no cover - hub always brings tqdm
        from tqdm import tqdm as _base  # type: ignore[no-redef]

    # snapshot_download makes three bars of this class: files fetched, bytes received
    # and bytes written. Adding all three reached 100% with half the download to come.
    # Neither byte bar alone will do: bytes written arrive in a few lumps (most of a file
    # at its end), and bytes received leave out what an interrupted download already has
    # on disk and what the Hub's chunk store did not need to send. So: the larger of the
    # two, which moves steadily and ends at the total.
    counted = {"received": 0, "written": 0}

    class _TaskTqdm(_base):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._kind = None
            if kwargs.get("unit") == "B":
                received = str(kwargs.get("desc") or "").startswith("Downloading")
                self._kind = "received" if received else "written"
            super().__init__(*args, **kwargs)

        def update(self, n: int | None = 1) -> Any:
            if task._cancel.is_set():
                raise _Cancelled(task.task_id)
            kind = getattr(self, "_kind", None)
            if n and kind:
                counted[kind] += int(n)
                task.downloaded_size = max(task.downloaded_size, *counted.values())
            return super().update(n)

    return _TaskTqdm


# -- Hub discovery -----------------------------------------------------------


def _model_row(m: Any) -> dict[str, Any]:
    size = getattr(m, "usedStorage", None) or getattr(m, "used_storage", None)
    params = None
    safetensors = getattr(m, "safetensors", None)
    if safetensors is not None:
        params = getattr(safetensors, "total", None)
    return {
        "repo_id": m.id,
        "name": m.id.split("/")[-1],
        "downloads": getattr(m, "downloads", None),
        "likes": getattr(m, "likes", None),
        "trending_score": getattr(m, "trending_score", None),
        "size": int(size) if size else None,
        "size_formatted": _human(size) if size else None,
        "params": int(params) if params else None,
        "params_formatted": _human_count(params) if params else None,
    }


def _human(n: int | None) -> str:
    value = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def _human_count(n: int | None) -> str:
    value = float(n or 0)
    for unit in ("", "K", "M", "B", "T"):
        if value < 1000 or unit == "T":
            return f"{value:.0f}{unit}" if not unit else f"{value:.1f}{unit}"
        value /= 1000
    return f"{value:.1f}T"


class HubIndex:
    """Read-only Hub queries behind /hf/search, /recommended and /model-info.

    Every method degrades to an empty result rather than raising: these back
    a browse screen, and an offline machine should show an empty list, not an
    error dialog over a feature the user did not invoke.
    """

    #: Only MLX-format repos are recommended; a search also finds GGUF ones,
    #: the other format br serves.
    #: Passed as `filter=`, not `library=`: huggingface_hub 1.x has no
    #: `library` parameter, and the TypeError it raised was swallowed by the
    #: degradation below, so every browse screen was silently empty.
    LIBRARY_FILTER = "mlx"
    SEARCH_FILTERS = ("mlx", "gguf")

    def __init__(self, endpoint: str | None = None, token: str | None = None) -> None:
        self.endpoint = endpoint or None
        self.token = token or None

    def _api(self) -> Any:
        from huggingface_hub import HfApi

        return HfApi(endpoint=self.endpoint, token=self.token)

    def search(self, query: str, limit: int = 30) -> list[dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for fmt in self.SEARCH_FILTERS:
            try:
                for m in self._api().list_models(
                        search=query or None, filter=fmt, sort="downloads", limit=limit):
                    rows.setdefault(m.id, {**_model_row(m), "format": fmt})
            except Exception as exc:  # noqa: BLE001 - offline or rate-limited:
                # an empty list, but LOGGED. Silently swallowing this is how a
                # wrong argument name read as "the Hub returned nothing".
                logger.warning("hub search (%s) failed: %s: %s", fmt, type(exc).__name__, exc)
        return sorted(rows.values(), key=lambda r: -(r["downloads"] or 0))[:limit]

    def recommended(self, limit: int = 20) -> dict[str, list[dict[str, Any]]]:
        def _listed(sort: str) -> list[dict[str, Any]]:
            try:
                return [
                    _model_row(m) for m in self._api().list_models(
                        filter=self.LIBRARY_FILTER, sort=sort, limit=limit
                    )
                ]
            except Exception as exc:  # noqa: BLE001 - see search()
                logger.warning(
                    "hub recommended(%s) failed: %s: %s", sort, type(exc).__name__, exc
                )
                return []

        return {"trending": _listed("trendingScore"), "popular": _listed("downloads")}

    def _readme(self, repo_id: str) -> str:
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id, "README.md", token=self.token, endpoint=self.endpoint)
            with open(path, encoding="utf-8", errors="replace") as fh:
                return _card_body(fh.read(_CARD_BYTES))
        except Exception as exc:  # noqa: BLE001 - a repo without a README still has a card
            logger.info("hub README for %s failed: %s", repo_id, exc)
            return ""

    def model_info(self, repo_id: str) -> dict[str, Any] | None:
        try:
            info = self._api().model_info(repo_id, files_metadata=True)
        except Exception as exc:  # noqa: BLE001 - unknown/private repo reads
            # as absent, but a transport failure is worth a line in the log.
            logger.info("hub model_info(%s) failed: %s", repo_id, exc)
            return None
        files = _sibling_rows(info)
        # What a download of this repo would take, or why there is none to take.
        try:
            plan, reason = plan_download(info.id, files), None
            total = plan.size
        except DownloadError as exc:
            plan, reason, total = None, str(exc), 0
        return {
            "repo_id": info.id,
            "name": info.id.split("/")[-1],
            "downloads": getattr(info, "downloads", None),
            "likes": getattr(info, "likes", None),
            "size": total,
            "size_formatted": _human(total),
            "files": _card_files(files),
            "gated": bool(getattr(info, "gated", False)),
            "tags": list(getattr(info, "tags", None) or []),
            # The Mac app's model card sheet: the README without its metadata header, and
            # whether this is an adapter, which cannot be served alone.
            "model_card": self._readme(info.id),
            "pipeline_tag": getattr(info, "pipeline_tag", None),
            "params_formatted": _model_row(info)["params_formatted"],
            "is_adapter": any(f["name"] == "adapter_config.json" for f in files),
            "format": plan.kind if plan else None,
            "download_files": [f["name"] for f in plan.files] if plan else [],
            "unavailable": reason,
        }
