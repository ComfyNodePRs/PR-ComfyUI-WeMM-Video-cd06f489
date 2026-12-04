import pytest
from pathlib import Path
import wemm_video_node as W
import backends.base as base

def make_node(): return W.WEMMVideo()

def test_input_types_shape():
    it = W.WEMMVideo.INPUT_TYPES()
    assert "model" in it["required"]
    assert it["required"]["model"][1]["options"] == sorted(set(__import__("model_manager").MODELS)), \
        it["required"]["model"][1]["options"]
    assert "images" in it["optional"] and "video" in it["optional"] and "audio" in it["optional"]
    # The node must be runnable standalone (no other output node in the graph)
    # and its text must surface in the UI results panel.
    assert W.WEMMVideo.OUTPUT_NODE is True

def test_run_requires_prompt_or_media():
    with pytest.raises(ValueError, match="prompt or media"):
        make_node().run(model="WeMM-Video-2B", system_prompt="", user_prompt="",
                        max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=50,
                        enable_thinking=False, fps=1.0, max_frames=4, total_pixels=262144,
                        gpu_layers=0, context_size=8192, threads=4)

def test_run_routes_to_correct_backend(monkeypatch, tmp_path):
    node = make_node()
    # fake download + media
    monkeypatch.setattr(W.model_manager, "ensure_downloaded",
        lambda name: tmp_path / name)
    monkeypatch.setattr(W.media_utils, "save_images", lambda t, d: [d / "i0.png"])
    captured = {}
    class FakeTb:
        def infer(self, r): captured["kind"]="bf16"; captured["req"]=r; return "bf16-out"
    class FakeGb:
        def infer(self, r): captured["kind"]="gguf"; return "gguf-out"
    monkeypatch.setattr(W, "TransformersBackend", lambda: FakeTb())
    monkeypatch.setattr(W, "GGUFBackend", lambda: FakeGb())
    import torch
    imgs = torch.rand(1, 8, 8, 3)
    out = node.run(model="WeMM-Video-2B", system_prompt="s", user_prompt="q",
                   max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=50,
                   enable_thinking=False, fps=1.0, max_frames=4, total_pixels=262144,
                   gpu_layers=0, context_size=8192, threads=4, images=imgs)
    # ComfyUI 0.47 only records history outputs / sends "executed" when the
    # node returns a ui payload, so the text must ride in both places.
    assert out == {"ui": {"text": ("bf16-out",)}, "result": ("bf16-out",)}
    assert captured["kind"] == "bf16"
    assert captured["req"].user_prompt == "q" and captured["req"].image_paths
    out2 = node.run(model="WeMM-Video-2B-GGUF", system_prompt="s", user_prompt="q",
                    max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=50,
                    enable_thinking=False, fps=1.0, max_frames=4, total_pixels=262144,
                    gpu_layers=0, context_size=8192, threads=4)
    assert out2 == {"ui": {"text": ("gguf-out",)}, "result": ("gguf-out",)} and captured["kind"] == "gguf"
