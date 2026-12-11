"""Colab runtime regressions: all six Whisper models, lazy execution and lost error messages."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.database import db
from app.main import app
from app.routers import jobs
from app.schemas import JobStatus, WebSocketEvent
from app.services.stt_pipeline import WhisperModelCache

MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo", "large-v3")
SPEC = importlib.util.spec_from_file_location(
    "check_stt_runtime", Path(__file__).resolve().parents[2] / "scripts/check_stt_runtime.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize("model_size", MODELS)
def test_model_names_are_supported_by_installed_faster_whisper(model_size):
    from faster_whisper.utils import available_models

    assert model_size in available_models()


@pytest.mark.parametrize("model_size", MODELS)
def test_cuda_load_failure_does_not_trigger_an_unnecessary_model_download(model_size, tmp_path, monkeypatch):
    from app.config import settings

    calls = []
    cpu_model = object()

    def load(size, *, device, local_files_only, **kwargs):
        calls.append((size, device, local_files_only))
        if device == "cuda":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return cpu_model

    monkeypatch.setattr(settings, "whisper_models_dir", tmp_path)
    monkeypatch.setattr("faster_whisper.WhisperModel", load)
    result, device, compute = WhisperModelCache().get_model(model_size, "cuda", "float16")
    assert result is cpu_model
    assert (device, compute) == ("cpu", "int8")
    assert calls == [(model_size, "cuda", True), (model_size, "cpu", True)]


def test_partial_model_cache_still_retries_downloading_missing_files(tmp_path, monkeypatch):
    from app.config import settings

    calls = []
    model = object()

    def load(size, *, local_files_only, **kwargs):
        calls.append(local_files_only)
        if local_files_only:
            raise RuntimeError("Unable to open file 'model.bin' in model cache")
        return model

    monkeypatch.setattr(settings, "whisper_models_dir", tmp_path)
    monkeypatch.setattr("faster_whisper.WhisperModel", load)
    assert WhisperModelCache().get_model("tiny", "cuda", "float16")[0] is model
    assert calls == [True, False]


def test_diagnostic_executes_the_lazy_whisper_generator(monkeypatch):
    consumed = []

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            def segments():
                consumed.append(True)
                yield SimpleNamespace(text="test")
            return segments(), SimpleNamespace(language="en")

    monkeypatch.setattr("faster_whisper.WhisperModel", Model)
    result = probe.check_runtime("cpu", "tiny")
    assert result["inference"] == "passed"
    assert consumed == [True]


def test_diagnostic_rejects_missing_cudnn_component_before_model_load(monkeypatch):
    monkeypatch.setattr("ctranslate2.get_cuda_device_count", lambda: 1)

    def load(name):
        if name == "libcudnn_ops.so.9":
            raise OSError("libcudnn_ops.so.9 missing")
        return object()

    monkeypatch.setattr(probe.ctypes, "CDLL", load)
    monkeypatch.setattr(probe.sys, "platform", "linux")
    with pytest.raises(OSError, match="libcudnn_ops"):
        probe.check_runtime("cuda")


@pytest.mark.asyncio
async def test_websocket_reconnect_restores_failure_message_even_without_previous_subscribers(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "db_path", tmp_path / "test.sqlite3")
    await db.init_db()
    project = await db.create_project(name="STT failed", video_path=str(tmp_path / "video.mp4"))
    await db.update_project_status(project.id, status=JobStatus.FAILED)
    manager = jobs.JobStreamManager()
    monkeypatch.setattr(jobs, "stream_manager", manager)
    await manager.broadcast(WebSocketEvent(
        event="job_failed", project_id=project.id, job_id="failed-job",
        message="Lỗi Speech-to-Text: libcublas.so.12 could not be loaded",
    ))
    with TestClient(app).websocket_connect(f"/api/jobs/ws/{project.id}") as socket:
        hello = socket.receive_json()
        assert hello["status"] == "failed"
        assert "libcublas.so.12" in hello["message"]
        socket.send_text("ping")
        assert socket.receive_json()["event"] == "pong"


@pytest.mark.asyncio
async def test_new_job_clears_a_previous_failure_message():
    manager = jobs.JobStreamManager()
    await manager.broadcast(WebSocketEvent(event="job_failed", project_id="p", message="old error"))
    await manager.broadcast(WebSocketEvent(event="job_started", project_id="p"))
    assert "p" not in manager._last_messages
