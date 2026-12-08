import pytest
from backends.base import InferenceRequest
from pathlib import Path
import backends.transformers_backend as tb

def req(**kw):
    base = dict(model_name="WeMM-Video-2B", model_path=Path("/m"),
                system_prompt="sys", user_prompt="hi",
                image_paths=[Path("/a.png"), Path("/b.png")],
                audio_path=None, video_path=None, use_video_audio=False)
    base.update(kw); return InferenceRequest(**base)

def test_build_messages_image_system_user():
    m = tb.TransformersBackend()._build_messages(req())
    assert m[0] == {"role": "system", "content": "sys"}
    c = m[1]["content"]
    assert c[0] == {"type": "image", "image": "/a.png"}
    assert c[1] == {"type": "image", "image": "/b.png"}
    assert c[-1] == {"type": "text", "text": "hi"}
    assert m[1]["role"] == "user"

def test_build_messages_video_audio_type():
    m = tb.TransformersBackend()._build_messages(
        req(system_prompt="", video_path=Path("/v.mp4"), use_video_audio=True))
    assert len(m) == 1  # no system msg
    item = [x for x in m[0]["content"] if x["type"] in ("video","video_audio")][0]
    assert item["type"] == "video_audio" and item["video"] == "/v.mp4"
    assert item["max_frames"] == 16 and item["total_pixels"] == 262144

def test_kernels_shim_neutralizes_strict_decorator(monkeypatch):
    # Reproduce the kernels>=0.19 behavior that rejects plain functions
    # passed to @use_kernelized_func (the WeMM-Video modeling code does
    # exactly this at import time).
    import transformers.integrations as ti
    def strict(*fns, **kwargs):
        for fn in fns:
            if not hasattr(fn, "kernel_layer_name"):
                raise ValueError(
                    f"Function `{fn.__name__}` is not decorated with "
                    "@use_kernel_forward_from_hub and cannot be used with @use_kernelized_func")
        def decorator(cls):
            return cls
        return decorator
    monkeypatch.setattr(ti, "use_kernelized_func", strict, raising=False)
    with pytest.raises(ValueError):
        strict(lambda x: x)
    tb._install_kernels_shim()
    class Attn:
        def f(self): pass
    assert ti.use_kernelized_func is not strict
    assert ti.use_kernelized_func(lambda x: x)(Attn) is Attn
    first = ti.use_kernelized_func
    tb._install_kernels_shim()  # idempotent
    assert ti.use_kernelized_func is first

def test_load_installs_shims_in_order(monkeypatch):
    tb._cache.clear()
    order = []
    monkeypatch.setattr(tb, "_install_kernels_shim", lambda: order.append("shim"))
    monkeypatch.setattr(tb, "_patch_wemm_remote_cache",
                        lambda: order.append("cache-patch"))
    class _Fake: pass
    monkeypatch.setattr(tb, "AutoProcessor", lambda **kw: order.append("proc") or _Fake())
    monkeypatch.setattr(tb, "AutoModelForImageTextToText",
                        lambda **kw: order.append("model") or _Fake())
    tb.TransformersBackend()._load(req())
    # shim first (before remote code imports), cache patch after the model
    # load (that is when the remote module enters sys.modules).
    assert order == ["shim", "proc", "model", "cache-patch"]

def test_load_raises_on_silent_cpu_offload(monkeypatch):
    # device_map="auto" never raises when VRAM is short: accelerate silently
    # places whole modules on cpu/disk, and the FP8 path then crashes deep
    # inside generate with "Expected a cuda device, but got: cpu". Detect the
    # offload at load time and fail with the same clear OOM message instead.
    tb._cache.clear()
    class Offloaded:
        hf_device_map = {"": "cpu", "model.language_model.layers.0": "cpu",
                         "model.language_model.layers.1": "cuda:0"}
    monkeypatch.setattr(tb, "AutoProcessor", lambda **kw: _FakeProc())
    monkeypatch.setattr(tb, "AutoModelForImageTextToText",
                        lambda **kw: Offloaded())
    with pytest.raises(RuntimeError, match="Out of memory"):
        tb.TransformersBackend()._load(req(model_name="WeMM-Video-4B-FP8"))
    # the half-offloaded model must not linger in the cache
    assert "WeMM-Video-4B-FP8" not in tb._cache

def test_load_ok_when_fully_on_gpu(monkeypatch):
    tb._cache.clear()
    class OnGpu:
        hf_device_map = {"": "cuda:0", "model.layers.0": "cuda:0"}
    monkeypatch.setattr(tb, "AutoProcessor", lambda **kw: _FakeProc())
    monkeypatch.setattr(tb, "AutoModelForImageTextToText",
                        lambda **kw: OnGpu())
    tb.TransformersBackend()._load(req(model_name="WeMM-Video-4B-FP8"))
    assert "WeMM-Video-4B-FP8" in tb._cache
    tb._cache.clear()

class _FakeProc:
    def apply_chat_template(self, *a, **kw):
        raise AssertionError("not used in _load tests")

def test_patch_wemm_remote_cache_adds_get_query_offset():
    # The WeMM remote code defines Qwen3_5DynamicCache as a bare class (no
    # Cache base), written against transformers 5.2. Newer hosts (5.25+)
    # call cache.get_query_offset(layer_idx) from masking_utils; the
    # standard semantics for non-MTP caches are get_seq_length(layer_idx).
    import sys as _sys
    import types as _types
    mod = _types.ModuleType("wemm_test_remote")
    class _FakeWemmCache:
        def get_seq_length(self, layer_idx=0):
            return 7
    mod.Qwen3_5DynamicCache = _FakeWemmCache
    _sys.modules["wemm_test_remote"] = mod
    try:
        assert "get_query_offset" not in _FakeWemmCache.__dict__
        tb._patch_wemm_remote_cache()
        inst = _FakeWemmCache()
        assert inst.get_query_offset(1) == 7
        first = _FakeWemmCache.__dict__["get_query_offset"]
        tb._patch_wemm_remote_cache()  # idempotent: no error, same function
        assert _FakeWemmCache.__dict__["get_query_offset"] is first
    finally:
        del _sys.modules["wemm_test_remote"]

def test_patch_wemm_remote_cache_skips_when_already_defined():
    import sys as _sys
    import types as _types
    mod = _types.ModuleType("wemm_test_remote2")
    class _FakeWemmCache:
        def get_seq_length(self, layer_idx=0):
            return 7
        def get_query_offset(self, layer_idx=0):
            return -1
    mod.Qwen3_5DynamicCache = _FakeWemmCache
    _sys.modules["wemm_test_remote2"] = mod
    try:
        tb._patch_wemm_remote_cache()
        assert _FakeWemmCache().get_query_offset(0) == -1  # untouched
    finally:
        del _sys.modules["wemm_test_remote2"]

def test_warns_on_unverified_transformers_version(monkeypatch, caplog):
    # The WeMM remote code is verified against 5.2.0; other major.minor
    # versions (e.g. 5.25) silently corrupt generation, so the backend must
    # warn loudly instead of failing.
    import logging
    import transformers

    monkeypatch.setattr(tb, "_warned_version", False, raising=False)
    monkeypatch.setattr(transformers, "__version__", "5.25.1", raising=False)
    with caplog.at_level(logging.WARNING):
        tb._warn_if_unverified_transformers()
    assert "5.2.0" in caplog.text and "5.25.1" in caplog.text

    # Verified version: no warning.
    monkeypatch.setattr(tb, "_warned_version", False, raising=False)
    monkeypatch.setattr(transformers, "__version__", "5.2.0", raising=False)
    with caplog.at_level(logging.WARNING):
        tb._warn_if_unverified_transformers()
    assert "transformers 5.2.0 detected" not in caplog.text

    # Warns at most once per process.
    monkeypatch.setattr(transformers, "__version__", "5.25.1", raising=False)
    with caplog.at_level(logging.WARNING):
        tb._warn_if_unverified_transformers()  # first call warns...
        tb._warn_if_unverified_transformers()  # ...second is silent
    assert caplog.text.count("Install the verified stack") == 1


def test_infer_uses_cache_and_decodes_slice(monkeypatch):
    tb._cache.clear()
    loads = []
    class FakeTokenizer:
        def decode(self, tokens, **kw):
            return "".join(str(t) for t in tokens)
    class FakeProc:
        tokenizer = FakeTokenizer()
        def apply_chat_template(self, msgs, **kw):
            return _DictInput({"input_ids": _Tensor([[1, 2, 3]])})
    class FakeModel:
        device, dtype = "cuda", "bfloat16"
        def generate(self, **kw): loads.append(kw); return _Tensor([[1, 2, 3, 4, 5]])
    class _Tensor:
        def __init__(self, v): self.v = v
        @property
        def shape(self): return (len(self.v), len(self.v[0]))
        def __getitem__(self, k):
            if isinstance(k, tuple):
                idx, sl = k
                return self.v[idx][sl]
            return self.v[k]
    class _DictInput(dict):
        def to(self, *a, **kw): return self
    monkeypatch.setattr(tb, "AutoProcessor", lambda **kw: FakeProc())
    monkeypatch.setattr(tb, "AutoModelForImageTextToText",
        lambda **kw: (loads.append(("load", kw)) or FakeModel()))
    backend = tb.TransformersBackend()
    out1 = backend.infer(req())
    out2 = backend.infer(req())
    assert out1 == "45"  # decodes tokens after the 3 prompt tokens
    load_calls = [x for x in loads if isinstance(x, tuple)]
    assert len(load_calls) == 1
    # Kernels must stay off: post-load kernelization downloads community
    # kernels from the hub and the WeMM modeling code is not kernels-compatible.
    assert load_calls[0][1].get("use_kernels") is False
