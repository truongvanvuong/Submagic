"""Repair Hugging Face symlinks restored as text files (e.g. from Drive).

O(1) header checks and a fixed list of blob candidates; O(B) only when B bytes
must be copied/downloaded. Never read a complete multi-GB model into memory.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import shutil
import uuid

logger = logging.getLogger(__name__)
_BLOB_POINTER = re.compile(r"\A\.\./\.\./blobs/(?:[0-9a-f]{2}/)?([0-9a-f]{40}|[0-9a-f]{64})\Z")


class WhisperCacheRepairError(RuntimeError):
    """Weights recovery failed independently of CPU/GPU selection."""


def _placeholder(path: Path) -> str | None:
    """Recognize only flattened/broken HF links, not arbitrary invalid binaries."""
    if path.is_symlink() and not path.exists():
        value = os.readlink(path)
    elif path.is_file() and path.stat().st_size <= 512:
        value = path.read_bytes().decode("ascii", errors="replace").strip()
    else:
        return None
    return value if _BLOB_POINTER.fullmatch(value) else None


def _is_whisper_binary(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 512:
        return False
    with path.open("rb") as stream:
        return b"WhisperSpec\x00" in stream.read(32)


def _install_blob(blob: Path, model: Path) -> None:
    temporary = model.with_name(f".submagic-{uuid.uuid4().hex}.tmp")
    try:
        try:
            os.link(blob, temporary)
        except OSError:
            shutil.copyfile(blob, temporary)
        os.replace(temporary, model)
    finally:
        temporary.unlink(missing_ok=True)


def repair_whisper_cache(model_size: str, cache_dir: str) -> bool:
    """Repair only a proven placeholder; keep its bytes for diagnosis/recovery.

    A normal online WhisperModel load reuses the corrupt cache. Force-download
    the affected weight file at the SAME revision instead of changing models,
    clearing every model, or retrying the same bad bytes on CPU.
    """
    from faster_whisper.utils import download_model
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = Path(download_model(model_size, cache_dir=cache_dir, local_files_only=True))
    except LocalEntryNotFoundError:
        return False
    model = snapshot / "model.bin"
    pointer = _placeholder(model)
    if pointer is None:
        return False

    repo = snapshot.parent.parent
    # Only the standard cache layout returned by the official downloader is repaired.
    parts = repo.name.removeprefix("models--").split("--")
    if snapshot.parent.name != "snapshots" or not repo.name.startswith("models--") or len(parts) != 2:
        raise WhisperCacheRepairError(f"Whisper '{model_size}': cache model.bin chứa liên kết hỏng ngoài cấu trúc Hugging Face.")
    repo_id = "/".join(parts)
    digest = _BLOB_POINTER.fullmatch(pointer).group(1)
    # HF versions use either flat or sharded blobs; scan these constant candidates.
    candidates = [snapshot / pointer, repo / "blobs" / digest, repo / "blobs" / digest[:2] / digest]
    backup = model.with_name(f".submagic-invalid-model-{uuid.uuid4().hex}.bin")
    backup.write_text(pointer, encoding="ascii")
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_relative_to(repo.resolve()) and _is_whisper_binary(resolved):
            _install_blob(resolved, model)
            logger.warning("Repaired Whisper '%s' cache link using existing weights.", model_size)
            return True

    logger.warning("Whisper '%s' model.bin is a text cache link, not weights. Re-downloading model.bin.", model_size)
    # The downloader may leave an existing snapshot file untouched even with force_download.
    # Its text is already recoverable in backup (including a dangling symlink).
    model.unlink()
    try:
        downloaded = Path(hf_hub_download(
            repo_id=repo_id, filename="model.bin", revision=snapshot.name,
            cache_dir=cache_dir, force_download=True,
        ))
        if not _is_whisper_binary(downloaded):
            raise WhisperCacheRepairError(f"Whisper '{model_size}': model.bin tải lại vẫn không phải weights CTranslate2.")
        if downloaded != model:
            _install_blob(downloaded, model)
    except Exception as exc:
        # Keep the diagnosable placeholder so a later retry can repair it again.
        _install_blob(backup, model)
        if isinstance(exc, WhisperCacheRepairError):
            raise
        raise WhisperCacheRepairError(f"Không thể phục hồi weights Whisper '{model_size}': {exc}") from exc
    logger.info("Repaired Whisper '%s' weights successfully.", model_size)
    return True
