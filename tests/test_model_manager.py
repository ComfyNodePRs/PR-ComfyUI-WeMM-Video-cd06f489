import json
import pytest
import model_manager as mm

def _write_index(d, n_shards):
    (d / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 100 * n_shards},
        "weight_map": {f"w{i}": f"model-{i:05d}-of-{n_shards:05d}.safetensors"
                       for i in range(1, n_shards + 1)},
    }))

def test_registry_has_exactly_eight_models():
    assert set(mm.MODELS) == {
        "WeMM-Video-2B","WeMM-Video-4B","WeMM-Video-9B","WeMM-Video-9B-FP8",
        "WeMM-Video-4B-FP8",
        "WeMM-Video-2B-GGUF","WeMM-Video-4B-GGUF","WeMM-Video-9B-GGUF",
    }
    assert mm.get_kind("WeMM-Video-9B") == "bf16"
    assert mm.get_kind("WeMM-Video-4B-GGUF") == "gguf"
    assert mm.get_model_info("WeMM-Video-2B")["repo_id"] == "tencent/WeMM-Video-2B"
    assert mm.get_model_info("WeMM-Video-9B-GGUF")["repo_id"] == "tencent/WeMM-Video-9B-GGUF"
    assert mm.get_model_info("WeMM-Video-9B-FP8")["repo_id"] == "tencent/WeMM-Video-9B-FP8"
    assert mm.get_kind("WeMM-Video-9B-FP8") == "bf16"
    assert mm.get_model_info("WeMM-Video-4B-FP8")["repo_id"] == "tencent/WeMM-Video-4B-FP8"
    assert mm.get_kind("WeMM-Video-4B-FP8") == "bf16"

def test_unknown_model_raises_with_valid_names():
    with pytest.raises(KeyError):
        mm.get_model_info("WeMM-Video-99B")

def test_is_downloaded_bf16_needs_index_and_shards(omni):
    d = omni / "WeMM-Video-2B"; d.mkdir(parents=True)
    assert mm.is_downloaded("WeMM-Video-2B") is False
    (d / "config.json").write_text("{}")
    assert mm.is_downloaded("WeMM-Video-2B") is False
    _write_index(d, 2)
    (d / "model-00001-of-00002.safetensors").write_text("x")
    assert mm.is_downloaded("WeMM-Video-2B") is False
    (d / "model-00002-of-00002.safetensors").write_text("x")
    assert mm.is_downloaded("WeMM-Video-2B") is True

def test_is_downloaded_bf16_single_shard_without_index(omni):
    d = omni / "WeMM-Video-4B"; d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    assert mm.is_downloaded("WeMM-Video-4B") is False
    (d / "model.safetensors").write_text("x")
    assert mm.is_downloaded("WeMM-Video-4B") is True

def test_is_downloaded_bf16_corrupt_index_counts_as_missing(omni):
    d = omni / "WeMM-Video-9B"; d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text("{not json")
    assert mm.is_downloaded("WeMM-Video-9B") is False

def test_is_downloaded_gguf_needs_all_three(omni):
    d = omni / "WeMM-Video-2B-GGUF"; d.mkdir(parents=True)
    (d / "language.gguf").write_text("x")
    assert mm.is_downloaded("WeMM-Video-2B-GGUF") is False
    (d / "mmproj.gguf").write_text("x"); (d / "audio.gguf").write_text("x")
    assert mm.is_downloaded("WeMM-Video-2B-GGUF") is True

def test_ensure_downloaded_skips_when_present(omni, monkeypatch):
    d = omni / "WeMM-Video-2B"; d.mkdir(parents=True)
    (d/"config.json").write_text("{}")
    _write_index(d, 2)
    (d / "model-00001-of-00002.safetensors").write_text("x")
    (d / "model-00002-of-00002.safetensors").write_text("x")
    calls = []
    monkeypatch.setattr(mm, "snapshot_download", lambda **kw: calls.append(kw) or d)
    result = mm.ensure_downloaded("WeMM-Video-2B")
    assert calls == [] and result == d

def test_ensure_downloaded_bf16_resumes_incomplete(omni, monkeypatch):
    d = omni / "WeMM-Video-9B"; d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    _write_index(d, 2)
    (d / "model-00001-of-00002.safetensors").write_text("x")
    def fake(**kw):
        (d / "model-00002-of-00002.safetensors").write_text("x")
        return d
    monkeypatch.setattr(mm, "snapshot_download", fake)
    assert mm.ensure_downloaded("WeMM-Video-9B") == d

def test_ensure_downloaded_bf16_raises_listing_missing_shards(omni, monkeypatch):
    d = omni / "WeMM-Video-9B"; d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    _write_index(d, 2)
    monkeypatch.setattr(mm, "snapshot_download", lambda **kw: d)
    with pytest.raises(RuntimeError, match="model-00002-of-00002.safetensors"):
        mm.ensure_downloaded("WeMM-Video-9B")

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
