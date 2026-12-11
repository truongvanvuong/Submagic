"""Reproduce the actual Colab 79-byte model.bin failure without network/GPU."""
from pathlib import Path
import os
import shutil

import pytest

from app.config import settings
from app.services.stt_pipeline import WhisperModelCache
from app.services.whisper_cache import WhisperCacheRepairError, repair_whisper_cache

DIGEST = "95d706516af777831fff6b2c35837dfb450afca078db361910d44a435b24dc2c"
POINTER = "../../blobs/95/" + DIGEST
ERROR = "Unsupported model binary version. This executable supports models with binary version v6 or below, but the model has binary version v774843950."
# Actual CTranslate2 Whisper header; synthetic payload is used only in mocked downloads.
WEIGHTS = b"\x06\x00\x00\x00\x0c\x00WhisperSpec\x00" + b"\x00" * 1024


@pytest.fixture
def cache(tmp_path, monkeypatch, request):
    from faster_whisper.utils import _MODELS

    model_size = getattr(request, "param", "tiny")
    root = tmp_path / "whisper"
    snapshot = root / ("models--" + _MODELS[model_size].replace("/", "--")) / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot.parent.parent / "refs").mkdir()
    (snapshot.parent.parent / "refs/main").write_text(snapshot.name)
    (snapshot / "model.bin").write_text(POINTER)
    # Use the real offline snapshot resolver; no fabricated snapshot path API.
    monkeypatch.setattr(settings, "whisper_models_dir", root)
    return root, snapshot


def test_reproduces_the_exact_binary_version_from_the_live_colab_placeholder(cache):
    import ctranslate2

    _, snapshot = cache
    assert (snapshot / "model.bin").stat().st_size == 79
    assert int.from_bytes((snapshot / "model.bin").read_bytes()[:4], "little") == 774843950
    with pytest.raises(RuntimeError, match="v774843950"):
        ctranslate2.models.Whisper(str(snapshot), device="cpu", compute_type="int8")


@pytest.mark.parametrize("layout", ["flat", "sharded"])
def test_recovers_existing_weights_without_downloading(cache, monkeypatch, layout):
    root, snapshot = cache
    blob = snapshot.parent.parent / "blobs" / (DIGEST if layout == "flat" else "95/" + DIGEST)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(WEIGHTS)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kw: pytest.fail("must not download"))
    assert repair_whisper_cache("tiny", str(root))
    assert (snapshot / "model.bin").read_bytes() == WEIGHTS
    assert not repair_whisper_cache("tiny", str(root))
    assert next(snapshot.glob(".submagic-invalid-model-*.bin")).read_text() == POINTER


def test_missing_blob_forces_only_model_bin_at_the_cached_revision(cache, monkeypatch):
    root, snapshot = cache
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        assert not (snapshot / "model.bin").exists()  # HF otherwise retains the bad pointer
        (snapshot / "model.bin").write_bytes(WEIGHTS)
        return str(snapshot / "model.bin")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    assert repair_whisper_cache("tiny", str(root))
    assert calls == [dict(repo_id="Systran/faster-whisper-tiny", filename="model.bin",
                          revision=snapshot.name, cache_dir=str(root), force_download=True)]


@pytest.mark.parametrize("dangling_link", [False, True])
def test_network_failure_keeps_a_retryable_placeholder(cache, monkeypatch, dangling_link):
    root, snapshot = cache
    model = snapshot / "model.bin"
    if dangling_link:
        model.unlink()
        model.symlink_to(POINTER)

    def fail(**kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fail)
    with pytest.raises(WhisperCacheRepairError, match="network unavailable"):
        repair_whisper_cache("tiny", str(root))
    assert model.read_text() == POINTER
    assert next(snapshot.glob(".submagic-invalid-model-*.bin")).read_text() == POINTER


def test_bad_download_is_rejected_and_original_placeholder_is_kept(cache, monkeypatch):
    root, snapshot = cache

    def download(**kwargs):
        (snapshot / "model.bin").write_bytes(b"invalid download" * 100)
        return str(snapshot / "model.bin")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(RuntimeError, match="không phải weights"):
        repair_whisper_cache("tiny", str(root))
    assert (snapshot / "model.bin").read_text() == POINTER


def test_failed_weight_download_is_not_repeated_on_cpu(cache, monkeypatch):
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs["device"])
        raise RuntimeError(ERROR)

    def download(**kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr("faster_whisper.WhisperModel", load)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(WhisperCacheRepairError, match="network unavailable"):
        WhisperModelCache().get_model("tiny", "cuda", "float16")
    assert calls == ["cuda"]


@pytest.mark.parametrize("content", [WEIGHTS, b"\x07\x00\x00\x00future format", b"../../blobs/../../outside", b"unrelated invalid file"])
def test_never_rewrites_valid_weights_or_unrecognized_corruption(cache, monkeypatch, content):
    root, snapshot = cache
    model = snapshot / "model.bin"
    model.write_bytes(content)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kw: pytest.fail("must not download"))
    assert not repair_whisper_cache("tiny", str(root))
    assert model.read_bytes() == content


@pytest.mark.parametrize("cache", ["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"], indirect=True)
def test_model_loader_repairs_colab_placeholder_then_keeps_cuda_and_compute_type(cache, monkeypatch, request):
    root, snapshot = cache
    calls = []
    result = object()

    def load(size, **kwargs):
        calls.append(kwargs)
        if (snapshot / "model.bin").read_bytes() != WEIGHTS:
            raise RuntimeError(ERROR)
        return result

    def download(**kwargs):
        (snapshot / "model.bin").write_bytes(WEIGHTS)
        return str(snapshot / "model.bin")

    monkeypatch.setattr("faster_whisper.WhisperModel", load)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    model_size = request.node.callspec.params["cache"]
    assert WhisperModelCache().get_model(model_size, "cuda", "float16") == (result, "cuda", "float16")
    assert len(calls) == 2
    assert all(c["device"] == "cuda" and c["compute_type"] == "float16" and c["local_files_only"] for c in calls)


def test_repaired_weights_survive_the_real_drive_backup_restore(cache, tmp_path, monkeypatch):
    from test_colab_runtime import runtime

    root, snapshot = cache
    drive, local = tmp_path / "drive/data", tmp_path / "local/data"
    original = drive / "models/whisper"
    shutil.copytree(root, original)
    runtime.prepare_data(drive, local)
    local_cache = local / "models/whisper"
    local_snapshot = local_cache / snapshot.relative_to(root)

    def download(**kwargs):
        blob = local_snapshot.parent.parent / "blobs" / DIGEST
        blob.parent.mkdir()
        blob.write_bytes(WEIGHTS)
        (local_snapshot / "model.bin").symlink_to(blob)
        return str(local_snapshot / "model.bin")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    assert repair_whisper_cache("tiny", str(local_cache))
    runtime.snapshot_data(local, drive)
    recovered = tmp_path / "next_vm/data"
    runtime.prepare_data(drive, recovered)
    recovered_model = recovered / "models/whisper" / snapshot.relative_to(root) / "model.bin"
    assert not recovered_model.is_symlink()
    assert recovered_model.read_bytes() == WEIGHTS
    assert not repair_whisper_cache("tiny", str(recovered / "models/whisper"))


@pytest.mark.skipif(not os.environ.get("SUBMAGIC_TEST_WHISPER_CACHE"), reason="Optional real cached Tiny weights")
def test_repaired_cache_loads_and_transcribes_with_real_whisper(cache, monkeypatch):
    import numpy as np
    from faster_whisper.utils import download_model

    root, snapshot = cache
    original = Path(download_model("tiny", cache_dir=os.environ["SUBMAGIC_TEST_WHISPER_CACHE"], local_files_only=True))
    shutil.copytree(original, snapshot, dirs_exist_ok=True, ignore=shutil.ignore_patterns("model.bin"))

    def download(**kwargs):
        # Isolate the recovery from network availability; use actual Tiny weights.
        (snapshot / "model.bin").symlink_to(original / "model.bin")
        return str(snapshot / "model.bin")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    model, device, compute = WhisperModelCache().get_model("tiny", "cpu", "int8")
    assert (device, compute) == ("cpu", "int8")
    segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="en", vad_filter=False, beam_size=1)
    list(segments)  # exercise the real lazy CTranslate2 inference after cache repair
