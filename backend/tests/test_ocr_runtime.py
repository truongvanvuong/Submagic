"""GPU selection must configure the actual RapidOCR modules, without changing OCR quality."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.services import ocr_engines
from rapidocr_onnxruntime.utils import UpdateParameters, read_yaml
from rapidocr_onnxruntime.main import DEFAULT_CFG_PATH


@pytest.mark.parametrize("provider,flag", [
    ("CUDAExecutionProvider", "cuda"),
    ("DmlExecutionProvider", "dml"),
    ("CPUExecutionProvider", None),
])
def test_acceleration_reaches_real_rapidocr_config(monkeypatch, provider, flag):
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        config = UpdateParameters()(deepcopy(read_yaml(DEFAULT_CFG_PATH)), **kwargs)
        captured["config"] = config
        session = SimpleNamespace(get_providers=lambda: [provider, "CPUExecutionProvider"])
        return SimpleNamespace(
            text_det=SimpleNamespace(infer=SimpleNamespace(session=session)),
            text_cls=SimpleNamespace(session=SimpleNamespace(session=session)),
            text_rec=SimpleNamespace(session=SimpleNamespace(session=session)),
        )

    monkeypatch.setattr("rapidocr_onnxruntime.RapidOCR", factory)
    monkeypatch.setattr(ocr_engines, "detect_hardware", lambda: SimpleNamespace(recommended_ocr_provider=provider))
    monkeypatch.delenv("SUBMAGIC_REQUIRE_OCR_CUDA", raising=False)
    cache = ocr_engines.OCREngineCache()
    cache.get_rapidocr(text_score=0.42, box_thresh=0.43, thresh=0.24, unclip_ratio=1.8)

    assert captured["config"]["Global"]["text_score"] == 0.42
    assert captured["config"]["Det"]["box_thresh"] == 0.43
    assert captured["config"]["Det"]["thresh"] == 0.24
    assert captured["config"]["Det"]["unclip_ratio"] == 1.8
    assert captured["config"]["Det"]["use_cuda"] == (flag == "cuda")
    assert captured["config"]["Cls"]["use_cuda"] == (flag == "cuda")
    assert captured["config"]["Rec"]["use_cuda"] == (flag == "cuda")
    assert captured["config"]["Det"]["use_dml"] == (flag == "dml")
    assert captured["config"]["Cls"]["use_dml"] == (flag == "dml")
    assert captured["config"]["Rec"]["use_dml"] == (flag == "dml")
    assert cache.get_rapidocr_providers()["text_rec"][0] == provider


def test_colab_rejects_silent_cpu_fallback_and_does_not_cache_it(monkeypatch):
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    engine = SimpleNamespace(
        text_det=SimpleNamespace(infer=SimpleNamespace(session=cpu)),
        text_cls=SimpleNamespace(session=SimpleNamespace(session=cpu)),
        text_rec=SimpleNamespace(session=SimpleNamespace(session=cpu)),
    )
    monkeypatch.setattr("rapidocr_onnxruntime.RapidOCR", lambda **kwargs: engine)
    monkeypatch.setattr(ocr_engines, "detect_hardware", lambda: SimpleNamespace(recommended_ocr_provider="CUDAExecutionProvider"))
    monkeypatch.setenv("SUBMAGIC_REQUIRE_OCR_CUDA", "1")
    cache = ocr_engines.OCREngineCache()
    with pytest.raises(RuntimeError, match="CUDA"):
        cache.get_rapidocr()
    assert cache._rapidocr is None


def test_unloaded_provider_report_does_not_initialize_models():
    assert ocr_engines.OCREngineCache().get_rapidocr_providers() == {}


@pytest.mark.asyncio
async def test_local_startup_stays_lazy_without_cuda_requirement(monkeypatch):
    from app.main import app, db, lifespan

    async def init():
        pass

    def unexpected_load():
        pytest.fail("Local startup must not require or initialize a GPU model")

    monkeypatch.delenv("SUBMAGIC_REQUIRE_OCR_CUDA", raising=False)
    monkeypatch.setattr(db, "init_db", init)
    monkeypatch.setattr(ocr_engines.ocr_engine_cache, "get_rapidocr", unexpected_load)
    async with lifespan(app):
        pass


@pytest.mark.asyncio
async def test_colab_startup_propagates_gpu_failure(monkeypatch):
    from app.main import app, db, lifespan

    async def init():
        pass

    def failed_load():
        raise RuntimeError("CUDA session unavailable")

    monkeypatch.setenv("SUBMAGIC_REQUIRE_OCR_CUDA", "1")
    monkeypatch.setattr(db, "init_db", init)
    monkeypatch.setattr(ocr_engines.ocr_engine_cache, "get_rapidocr", failed_load)
    with pytest.raises(RuntimeError, match="CUDA session unavailable"):
        async with lifespan(app):
            pytest.fail("Colab must not serve a healthy backend with failed GPU initialization")


def test_real_cpu_model_preserves_chinese_recognition(monkeypatch):
    """Compare real ONNX inference with the old constructor on identical Chinese pixels."""
    from rapidocr_onnxruntime import RapidOCR

    font_path = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    model = ocr_engines.settings.data_dir / "models" / "ch_PP-OCRv5_rec_infer.onnx"
    if not font_path.exists() or not model.exists():
        pytest.skip("Optional local Chinese font and PP-OCRv5 model are not installed")
    monkeypatch.setattr(ocr_engines, "detect_hardware", lambda: SimpleNamespace(recommended_ocr_provider="CPUExecutionProvider"))
    monkeypatch.delenv("SUBMAGIC_REQUIRE_OCR_CUDA", raising=False)
    monkeypatch.delenv("SUBMAGIC_RAPIDOCR_REC_MODEL", raising=False)
    image = Image.new("RGB", (800, 100), "black")
    ImageDraw.Draw(image).text((20, 18), "誰能想到東方不敗也敗在別人手下了", font=ImageFont.truetype(str(font_path), 36), fill="white", stroke_width=1)
    pixels = np.asarray(image)[:, :, ::-1].copy()
    baseline = RapidOCR(
        intra_op_num_threads=ocr_engines._resolve_ocr_cpu_threads(), inter_op_num_threads=1,
        rec_model_path=str(model),
    )
    updated = ocr_engines.OCREngineCache().get_rapidocr()
    before, _ = baseline(pixels)
    after, _ = updated(pixels)
    assert before and after
    assert [(item[1], item[2]) for item in after] == [(item[1], item[2]) for item in before]
    assert np.array_equal(np.asarray(after[0][0]), np.asarray(before[0][0]))
