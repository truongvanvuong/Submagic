"""Colab-only local data staging and incremental Drive snapshots (standard library only).

One Colab session owns a persistent data directory. The live SQLite database never
runs on Drive. Snapshots use SQLite's online backup API, including committed WAL
transactions, and relocate paths in the COPY so local/Drive projects remain usable.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

logger = logging.getLogger(__name__)
_SYNC_LOCK = threading.Lock()
_DATA_FOLDERS = ("projects", "crops", "audio", "models", "exports")
_DATABASE = "sub_magic.sqlite3"
_PATH_COLUMNS = {
    "projects": ("video_path",),
    "extraction_history": ("video_path", "export_srt_path", "export_vtt_path"),
}
_TUNNEL_URL = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com\b")


def _stop_tunnel(process) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def start_cloudflare_tunnel(binary: Path, port: int, *, previous=None, state=None,
                           log_path: Path = Path("/tmp/cloudflared.log"), wait_seconds: float = 60) -> dict:
    """Create at most ONE Quick Tunnel, reusing a live one on the same port.

    O(n) streaming linear scan of n new log bytes; a bounded string buffer and
    fixed-size state dict use O(1) space. A 429 gets bounded exponential backoff
    (60..600 seconds), never a tight retry loop or a different-protocol retry.
    """
    if state is None:
        state = {}
    target = f"http://127.0.0.1:{port}"
    process = previous
    reuse = process is not None and process.poll() is None
    if reuse and target not in process.args:
        _stop_tunnel(process)
        reuse = False
    if reuse and state.get("pid") == process.pid and state.get("url"):
        return dict(process=process, url=state["url"], status="reused", detail="", retry_after=0)
    remaining = max(0, int(state.get("retry_at", 0) - time.time() + 0.999))
    if not reuse and remaining:
        return dict(process=previous, url=None, status="cooldown", detail="", retry_after=remaining)

    log_path = Path(log_path)
    if not reuse:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("w", encoding="utf-8") as output:
                process = subprocess.Popen(
                    [str(binary), "tunnel", "--url", target, "--no-autoupdate"],
                    stdout=output, stderr=subprocess.STDOUT,
                )
        except OSError as exc:
            return dict(process=None, url=None, status="error", detail=str(exc), retry_after=0)
        state.update(pid=process.pid, port=port, url=None)

    deadline = time.monotonic() + wait_seconds
    recent = ""
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as reader:
            while True:
                chunk = reader.read(64 * 1024)
                recent = recent + chunk
                # Provisioning 429 is different from an app's HTTP 429 under load.
                if re.search(r"quick tunnel provisioning failed with status\s+429\b", recent, re.I):
                    _stop_tunnel(process)
                    failures = min(int(state.get("rate_limit_failures", 0)) + 1, 5)
                    delay = min(60 * 2 ** (failures - 1), 600)
                    state.update(retry_at=time.time() + delay, rate_limit_failures=failures, url=None)
                    return dict(process=process, url=None, status="rate_limited", detail=recent[-1500:], retry_after=delay)
                code = process.poll()
                if code is not None:
                    # Drain any final message written between read() and process exit.
                    recent = (recent + reader.read(8192))[-8192:]
                    if re.search(r"quick tunnel provisioning failed with status\s+429\b", recent, re.I):
                        # Re-enter once to classify the final 429 and set backoff.
                        continue
                    return dict(process=process, url=None, status="exited", detail=recent[-1500:], retry_after=0)
                match = _TUNNEL_URL.search(recent)
                if match:
                    url = match.group(0)
                    state.update(pid=process.pid, port=port, url=url, retry_at=0, rate_limit_failures=0)
                    return dict(process=process, url=url, status="reused" if reuse else "ready", detail="", retry_after=0)
                recent = recent[-8192:]
                if time.monotonic() >= deadline:
                    _stop_tunnel(process)
                    return dict(process=process, url=None, status="timeout", detail=recent[-1500:], retry_after=0)
                time.sleep(1)
    except BaseException:
        _stop_tunnel(process)
        raise


def configure_gemini_secret(environment: dict[str, str], userdata) -> str:
    """Read one Colab Secret into the child env; return only a non-secret status.

    O(k) time/space to trim a key of length k (linear scan); a dict keeps the
    subprocess environment independent of the notebook's global os.environ.
    Existing environment/.env/web-key fallbacks remain available without Secrets.
    """
    try:
        value = (userdata.get("GEMINI_API_KEY") or "").strip()
    except userdata.SecretNotFoundError:
        return "missing"
    except userdata.NotebookAccessError:
        return "denied"
    except userdata.TimeoutException:
        return "timeout"
    if not value:
        return "empty"
    environment["GEMINI_API_KEY"] = value
    return "configured"


def cuda_library_path(site_packages: Path, inherited: str = "") -> str:
    """O(n) scan + Set dedup; prefer the backend venv's CUDA 12/cuDNN over system copies.

    Set this in the child environment BEFORE starting Python: CTranslate2 loads
    cuDNN components lazily, so preloading only ONNX's main libraries is insufficient.
    """
    site = Path(site_packages)
    candidates = [site / "nvidia/cublas/lib", site / "nvidia/cudnn/lib"]
    candidates.extend((site / "nvidia").glob("*/lib"))
    candidates.append(site / "torch/lib")
    paths: list[str] = []
    seen: set[str] = set()
    for directory in candidates:
        value = str(directory)
        if directory.is_dir() and value not in seen:
            paths.append(value)
            seen.add(value)
    for value in inherited.split(os.pathsep):
        if value and value not in seen:
            paths.append(value)
            seen.add(value)
    return os.pathsep.join(paths)


def _files(root: Path):
    """Linear scan, streaming paths; do not enumerate .git, venvs or node_modules."""
    for folder in _DATA_FOLDERS:
        base = root / folder
        if base.is_dir():
            for directory, subdirectories, filenames in os.walk(base):
                subdirectories[:] = [name for name in subdirectories if name != ".locks"]
                for filename in filenames:
                    path = Path(directory) / filename
                    if (
                        not filename.startswith(".submagic-")
                        and not filename.endswith((".incomplete", ".download", ".tmp", ".lock"))
                        and path.is_file()
                    ):
                        yield path


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".submagic-{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".submagic-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _backup_database(source: Path, destination: Path, old_root: Path, new_root: Path) -> None:
    """O(r) row scans in SQLite; fixed table/column names, no per-row queries."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as incoming:
        with closing(sqlite3.connect(destination)) as outgoing:
            incoming.backup(outgoing, pages=256)
            # A single portable database file, with no WAL sidecars to copy to Drive.
            outgoing.execute("PRAGMA journal_mode=DELETE")
            prefix = old_root.resolve().as_posix().rstrip("/") + "/"
            replacement = new_root.resolve().as_posix().rstrip("/") + "/"
            for table, columns in _PATH_COLUMNS.items():
                existing = {row[1] for row in outgoing.execute(f'PRAGMA table_info("{table}")')}
                for column in columns:
                    if column in existing:
                        outgoing.execute(
                            f'UPDATE "{table}" SET "{column}" = ? || substr("{column}", ?) '
                            f'WHERE substr("{column}", 1, ?) = ?',
                            (replacement, len(prefix) + 1, len(prefix), prefix),
                        )
            outgoing.commit()


def prepare_data(persistent: Path, runtime: Path) -> bool:
    """Restore once per VM; rerunning a notebook must never overwrite newer live data."""
    persistent, runtime = Path(persistent).resolve(), Path(runtime).resolve()
    if persistent == runtime or persistent in runtime.parents or runtime in persistent.parents:
        raise ValueError("Persistent and runtime data directories must be separate.")
    runtime.mkdir(parents=True, exist_ok=True)
    marker = runtime / ".colab-origin.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8"))["persistent"] != str(persistent):
            raise ValueError("This runtime belongs to another Drive directory; choose a new runtime directory.")
        return False
    state = {}
    for source in _files(persistent):
        # Each changed file is copied once; per-file I/O is required to preserve media/model bytes.
        relative = source.relative_to(persistent)
        target = runtime / relative
        _copy_atomic(source, target)
        stat = target.stat()
        state[relative.as_posix()] = [stat.st_size, stat.st_mtime_ns]
    if (persistent / _DATABASE).is_file():
        _backup_database(persistent / _DATABASE, runtime / _DATABASE, persistent, runtime)
    _write_json(runtime / ".colab-backup-state.json", state)
    _write_json(marker, {"persistent": str(persistent)})
    return True


def snapshot_data(runtime: Path, persistent: Path) -> dict:
    """O(n + B) time, O(n) manifest space; only changed bytes B are sent to Drive.

    Media are immutable after writing. The DB snapshot is taken BEFORE enumerating
    media so files referenced by its committed rows already exist during the copy.
    Extra old files are retained on Drive; snapshots never delete user data.
    """
    runtime, persistent = Path(runtime).resolve(), Path(persistent).resolve()
    marker = runtime / ".colab-origin.json"
    if not marker.exists() or json.loads(marker.read_text(encoding="utf-8"))["persistent"] != str(persistent):
        raise ValueError("Runtime was not prepared for this Drive directory.")
    with _SYNC_LOCK:
        persistent.mkdir(parents=True, exist_ok=True)
        state_path = runtime / ".colab-backup-state.json"
        previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        current = {}
        copied = copied_bytes = 0
        with tempfile.TemporaryDirectory(prefix="submagic-snapshot-", dir=runtime.parent) as temporary:
            database = Path(temporary) / _DATABASE
            if (runtime / _DATABASE).is_file():
                _backup_database(runtime / _DATABASE, database, runtime, persistent)
            for source in _files(runtime):
                try:
                    stat = source.stat()
                    relative = source.relative_to(runtime).as_posix()
                    signature = [stat.st_size, stat.st_mtime_ns]
                    if previous.get(relative) != signature:
                        # The manifest avoids a slow Drive metadata request for every unchanged file.
                        _copy_atomic(source, persistent / relative)
                        copied += 1
                        copied_bytes += stat.st_size
                    current[relative] = signature
                except FileNotFoundError:
                    # A user may delete a project during a snapshot; retry surviving files next time.
                    continue
            if database.exists():
                _copy_atomic(database, persistent / _DATABASE)
        result = {"copied_files": copied, "copied_bytes": copied_bytes, "saved_at": time.time()}
        _write_json(state_path, current)
        _write_json(runtime / ".colab-last-backup.json", result)
        return result


def backup_loop(runtime: Path, persistent: Path, stop: threading.Event, interval: float = 60.0) -> None:
    """Notebook daemon thread: Drive latency must never block OCR or its event loop."""
    while not stop.wait(interval):
        try:
            result = snapshot_data(runtime, persistent)
            print(f"[Drive backup] OK: {result['copied_files']} changed files", flush=True)
        except Exception as exc:
            logger.exception("Drive snapshot failed; local data retained and the next interval will retry")
            print(f"[Drive backup] FAILED: {exc}. Local data retained; retry in {interval:g}s.", flush=True)
