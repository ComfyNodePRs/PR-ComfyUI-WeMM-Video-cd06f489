import pytest
import model_manager as mm

def test_registry_has_exactly_six_models():
    assert set(mm.MODELS) == {
        "WeMM-Video-2B","WeMM-Video-4B","WeMM-Video-9B",
        "WeMM-Video-2B-GGUF","WeMM-Video-4B-GGUF","WeMM-Video-9B-GGUF",
    }
    assert mm.get_kind("WeMM-Video-9B") == "bf16"
    assert mm.get_kind("WeMM-Video-4B-GGUF") == "gguf"
    assert mm.get_model_info("WeMM-Video-2B")["repo_id"] == "tencent/WeMM-Video-2B"
    assert mm.get_model_info("WeMM-Video-9B-GGUF")["repo_id"] == "tencent/WeMM-Video-9B-GGUF"

def test_unknown_model_raises_with_valid_names():
    with pytest.raises(KeyError):
        mm.get_model_info("WeMM-Video-99B")

def test_is_downloaded_bf16(omni):
    d = omni / "WeMM-Video-2B"; d.mkdir(parents=True)
    assert mm.is_downloaded("WeMM-Video-2B") is False
    (d / "config.json").write_text("{}")
    assert mm.is_downloaded("WeMM-Video-2B") is True

def test_is_downloaded_gguf_needs_all_three(omni):
    d = omni / "WeMM-Video-2B-GGUF"; d.mkdir(parents=True)
    (d / "language.gguf").write_text("x")
    assert mm.is_downloaded("WeMM-Video-2B-GGUF") is False
    (d / "mmproj.gguf").write_text("x"); (d / "audio.gguf").write_text("x")
    assert mm.is_downloaded("WeMM-Video-2B-GGUF") is True

def test_ensure_downloaded_skips_when_present(omni, monkeypatch):
    d = omni / "WeMM-Video-2B"; d.mkdir(parents=True); (d/"config.json").write_text("{}")
    calls = []
    monkeypatch.setattr(mm, "snapshot_download", lambda **kw: calls.append(kw) or d)
    result = mm.ensure_downloaded("WeMM-Video-2B")
    assert calls == [] and result == d

def test_ensure_downloaded_gguf_downloads_only_gguf(omni, monkeypatch):
    d = omni / "WeMM-Video-4B-GGUF"; d.mkdir(parents=True)
    seen = {}
    def fake(**kw):
        seen.update(kw)
        for f in mm.REQUIRED_GGUF_FILES: (d/f).write_text("x")
        return d
    monkeypatch.setattr(mm, "snapshot_download", fake)
    mm.ensure_downloaded("WeMM-Video-4B-GGUF")
    assert seen["allow_patterns"] == ["*.gguf"]
    assert seen["repo_id"] == "tencent/WeMM-Video-4B-GGUF"

def test_ensure_downloaded_raises_on_incomplete(omni, monkeypatch):
    d = omni / "WeMM-Video-9B-GGUF"; d.mkdir(parents=True)
    monkeypatch.setattr(mm, "snapshot_download", lambda **kw: d)  # creates nothing
    with pytest.raises(RuntimeError, match="Incomplete WeMM download"):
        mm.ensure_downloaded("WeMM-Video-9B-GGUF")
