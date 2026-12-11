"""Real filesystem + WAL SQLite checks for Colab staging and Drive recovery."""
import importlib.util
import json
import sqlite3
import os
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "colab_runtime", Path(__file__).resolve().parents[2] / "scripts" / "colab_runtime.py"
)
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


def test_cuda_library_path_uses_the_backend_venv_and_preserves_existing_paths(tmp_path):
    site = tmp_path / "venv/lib/python3.11/site-packages"
    (site / "nvidia/cublas/lib").mkdir(parents=True)
    (site / "nvidia/cudnn/lib").mkdir(parents=True)
    (site / "torch/lib").mkdir(parents=True)
    inherited = os.pathsep.join([str(site / "nvidia/cublas/lib"), "/usr/local/cuda/lib64"])
    paths = runtime.cuda_library_path(site, inherited).split(os.pathsep)
    assert paths.count(str(site / "nvidia/cublas/lib")) == 1
    assert str(site / "nvidia/cudnn/lib") in paths
    assert str(site / "torch/lib") in paths
    assert paths.index(str(site / "nvidia/cudnn/lib")) < paths.index("/usr/local/cuda/lib64")


def test_cuda_library_path_does_not_add_missing_directories_or_empty_cwd(tmp_path):
    inherited = os.pathsep + "/existing" + os.pathsep * 2
    assert runtime.cuda_library_path(tmp_path / "empty", inherited) == "/existing"


@pytest.fixture
def data(tmp_path):
    drive, local = tmp_path / "drive_under_score" / "data", tmp_path / "local" / "data"
    (drive / "projects" / "uploads").mkdir(parents=True)
    (drive / "projects" / "uploads" / "film.mp4").write_bytes(b"original video bytes")
    with sqlite3.connect(drive / "sub_magic.sqlite3") as db:
        db.execute("CREATE TABLE projects (video_path TEXT, text TEXT)")
        db.execute("INSERT INTO projects VALUES (?, ?)", ((drive / "projects/uploads/film.mp4").as_posix(), "誰能想到東方不敗"))
        db.execute("CREATE TABLE extraction_history (video_path TEXT, export_srt_path TEXT, export_vtt_path TEXT)")
        db.execute("INSERT INTO extraction_history VALUES (?, ?, NULL)", (
            (drive / "projects/uploads/film.mp4").as_posix(), (drive / "exports/result.srt").as_posix(),
        ))
    return drive, local


def test_round_trip_preserves_quality_data_and_portable_paths(data, tmp_path):
    drive, local = data
    assert runtime.prepare_data(drive, local)
    with sqlite3.connect(local / "sub_magic.sqlite3") as db:
        assert db.execute("SELECT * FROM projects").fetchone() == (
            (local / "projects/uploads/film.mp4").as_posix(), "誰能想到東方不敗",
        )
    (local / "exports").mkdir()
    (local / "exports/result.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n誰能想到東方不敗\n", encoding="utf-8")
    result = runtime.snapshot_data(local, drive)
    assert result["copied_files"] == 1  # the unchanged video is not sent to Drive again
    assert (drive / "exports/result.srt").read_bytes() == (local / "exports/result.srt").read_bytes()
    with sqlite3.connect(drive / "sub_magic.sqlite3") as db:
        assert db.execute("SELECT video_path FROM projects").fetchone()[0].startswith(drive.as_posix())
        assert db.execute("SELECT export_srt_path FROM extraction_history").fetchone()[0] == (drive / "exports/result.srt").as_posix()
    recovered = tmp_path / "next_vm/data"
    runtime.prepare_data(drive, recovered)
    with sqlite3.connect(recovered / "sub_magic.sqlite3") as db:
        assert db.execute("SELECT video_path FROM projects").fetchone()[0].startswith(recovered.as_posix())
    assert (recovered / "exports/result.srt").read_bytes() == (local / "exports/result.srt").read_bytes()


def test_snapshot_includes_committed_wal_and_does_not_modify_live_paths(data):
    drive, local = data
    runtime.prepare_data(drive, local)
    with sqlite3.connect(local / "sub_magic.sqlite3") as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("UPDATE projects SET text = '新增字幕' ")
        writer.commit()
        runtime.snapshot_data(local, drive)
        assert writer.execute("SELECT video_path FROM projects").fetchone()[0].startswith(local.as_posix())
        with sqlite3.connect(drive / "sub_magic.sqlite3") as saved:
            assert saved.execute("SELECT text FROM projects").fetchone()[0] == "新增字幕"
            assert saved.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


def test_rerun_preserves_unsaved_local_work(data):
    drive, local = data
    runtime.prepare_data(drive, local)
    with sqlite3.connect(local / "sub_magic.sqlite3") as db:
        db.execute("UPDATE projects SET text = 'new local work'")
    assert runtime.prepare_data(drive, local) is False
    with sqlite3.connect(local / "sub_magic.sqlite3") as db:
        assert db.execute("SELECT text FROM projects").fetchone()[0] == "new local work"


def test_partial_model_downloads_are_not_sent_to_drive(data):
    drive, local = data
    runtime.prepare_data(drive, local)
    (local / "models/.locks").mkdir(parents=True)
    (local / "models/.locks/token").write_bytes(b"lock")
    (local / "models/weights.bin.incomplete").write_bytes(b"partial weights")
    (local / "models/recognizer.download").write_bytes(b"partial ONNX")
    (local / "models/recognizer.onnx").write_bytes(b"complete weights")
    assert runtime.snapshot_data(local, drive)["copied_files"] == 1
    assert (drive / "models/recognizer.onnx").read_bytes() == b"complete weights"
    assert not (drive / "models/weights.bin.incomplete").exists()
    assert not (drive / "models/recognizer.download").exists()
    assert not (drive / "models/.locks").exists()


def test_snapshot_failure_preserves_previous_backup_and_retries(data, monkeypatch):
    drive, local = data
    runtime.prepare_data(drive, local)
    before = (drive / "sub_magic.sqlite3").read_bytes()
    (local / "crops").mkdir()
    (local / "crops/new.jpg").write_bytes(b"image")
    copy = runtime._copy_atomic

    def fail(source, destination):
        if source.suffix == ".jpg":
            raise OSError("Drive disconnected")
        return copy(source, destination)

    monkeypatch.setattr(runtime, "_copy_atomic", fail)
    with pytest.raises(OSError, match="Drive disconnected"):
        runtime.snapshot_data(local, drive)
    assert (drive / "sub_magic.sqlite3").read_bytes() == before
    assert "crops/new.jpg" not in json.loads((local / ".colab-backup-state.json").read_text())
    monkeypatch.setattr(runtime, "_copy_atomic", copy)
    assert runtime.snapshot_data(local, drive)["copied_files"] == 1


def test_relocation_does_not_rewrite_another_directory_with_same_prefix(data):
    drive, local = data
    with sqlite3.connect(drive / "sub_magic.sqlite3") as db:
        db.execute("INSERT INTO projects VALUES (?, 'external')", (drive.as_posix() + "_other/film.mp4",))
    runtime.prepare_data(drive, local)
    with sqlite3.connect(local / "sub_magic.sqlite3") as db:
        assert db.execute("SELECT video_path FROM projects WHERE text = 'external'").fetchone()[0] == drive.as_posix() + "_other/film.mp4"


def test_refuses_overlapping_directories_and_different_drive(data):
    drive, local = data
    with pytest.raises(ValueError, match="separate"):
        runtime.prepare_data(drive, drive / "nested")
    runtime.prepare_data(drive, local)
    with pytest.raises(ValueError, match="another Drive"):
        runtime.prepare_data(drive.parent / "other", local)
