import os

from src.model.weights import DINOV2, HF_FILES, ckpt_dir
from src.model.network import MULTI_STEP


def test_ckpt_dir_is_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ckpt_dir("VOSR") == os.path.join(str(tmp_path), "VOSR", "preset", "ckpts")


def test_files_cover_models():
    for m in ["VOSR_0.5B_ms", "VOSR_0.5B_os", "VOSR_1.4B_os"]:
        assert f"{m}/args.json" in HF_FILES and f"{m}/checkpoints/ema_model.safetensors" in HF_FILES
    assert MULTI_STEP <= {f.split("/")[0] for f in HF_FILES}
    assert len(HF_FILES) == len(set(HF_FILES)) == 11 and DINOV2 == ["dinov2_vitb14", "dinov2_vitl14"]
