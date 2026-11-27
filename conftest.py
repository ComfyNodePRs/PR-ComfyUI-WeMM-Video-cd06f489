import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_manager  # noqa: E402


@pytest.fixture
def omni(tmp_path, monkeypatch):
    monkeypatch.setenv("COMFYUI_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(model_manager, "_comfy_models_dir", lambda: tmp_path / "models")
    return tmp_path / "models" / "omni"
