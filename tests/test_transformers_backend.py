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

def test_load_installs_kernels_shim_before_from_pretrained(monkeypatch):
    tb._cache.clear()
    order = []
    monkeypatch.setattr(tb, "_install_kernels_shim", lambda: order.append("shim"))
    class _Fake: pass
    monkeypatch.setattr(tb, "AutoProcessor", lambda **kw: order.append("proc") or _Fake())
    monkeypatch.setattr(tb, "AutoModelForImageTextToText",
                        lambda **kw: order.append("model") or _Fake())
    tb.TransformersBackend()._load(req())
    assert order[0] == "shim"
    assert "proc" in order and "model" in order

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
