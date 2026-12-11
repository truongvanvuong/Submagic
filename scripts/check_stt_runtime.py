"""Check the same CTranslate2/CUDA runtime used by STT, in an isolated process.

Without --model this only verifies libraries/device support (no model download).
With --model tiny it also downloads/loads Tiny and executes the lazy transcription
generator on synthetic audio, exercising CUDA inference without private video data.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def check_runtime(device: str, model_size: str | None = None, cache_dir: str | None = None, offline: bool = False, repair_cache: bool = False) -> dict:
    import ctranslate2

    result = {
        "device": device,
        "faster_whisper": importlib.metadata.version("faster-whisper"),
        "ctranslate2": importlib.metadata.version("ctranslate2"),
    }
    if device == "cuda":
        if ctranslate2.get_cuda_device_count() < 1:
            raise RuntimeError("CTranslate2 không tìm thấy GPU CUDA. Kiểm tra accelerator T4 và driver.")
        if sys.platform.startswith("linux"):
            # Test components loaded lazily by Whisper, not only ONNX's main cuDNN library.
            for name in ("libcublas.so.12", "libcublasLt.so.12", "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"):
                ctypes.CDLL(name)
        supported = sorted(ctranslate2.get_supported_compute_types("cuda"))
        if "float16" not in supported:
            raise RuntimeError(f"GPU không hỗ trợ Whisper float16: {supported}")
        result["compute_types"] = supported

    if model_size:
        import numpy as np
        from faster_whisper import WhisperModel

        if repair_cache:
            if offline or not cache_dir:
                raise ValueError("--repair-cache cần --cache-dir và không dùng cùng --offline.")
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
            from app.services.whisper_cache import repair_whisper_cache

            result["cache_repaired"] = repair_whisper_cache(model_size, cache_dir)
        compute = "float16" if device == "cuda" else "int8"
        model = WhisperModel(
            model_size, device=device, compute_type=compute,
            download_root=cache_dir, cpu_threads=2, local_files_only=offline,
        )
        segments, _ = model.transcribe(
            np.zeros(16000, dtype=np.float32), language="en", vad_filter=False,
            beam_size=1, word_timestamps=True, condition_on_previous_text=False,
        )
        # Force the generator: constructing the model alone does not exercise GPU inference.
        for _ in segments:
            pass
        result.update(model=model_size, inference="passed", compute_type=compute)
    result["status"] = "ok"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model", choices=("tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"))
    parser.add_argument("--cache-dir", default=os.environ.get("WHISPER_MODELS_DIR"))
    parser.add_argument("--offline", action="store_true", help="Use only already-cached model files")
    parser.add_argument("--repair-cache", action="store_true", help="Repair a flattened HF model.bin link before inference")
    args = parser.parse_args()
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    print(json.dumps(check_runtime(args.device, args.model, args.cache_dir, args.offline, args.repair_cache), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
