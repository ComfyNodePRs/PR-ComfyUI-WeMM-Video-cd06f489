import pytest
from pathlib import Path
import wemm_video_node as W
import backends.base as base
from think_parser import OPEN, CLOSE

GIB = 1024 ** 3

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
    # -1 must be selectable on the auto-resolvable parameters.
    assert it["required"]["max_new_tokens"][1]["min"] == -1
    assert it["required"]["fps"][1]["min"] == -1.0
    assert it["required"]["max_frames"][1]["min"] == -1
    assert it["required"]["total_pixels"][1]["min"] == -1
    assert it["required"]["context_size"][1]["min"] == -1
    assert it["required"]["context_size"][1]["default"] == 8192

def test_return_shape_and_slot_order():
    # "text" must stay at slot 0 so saved-workflow links (by index) keep
    # pointing at the answer; "thinking" is the new trailing slot.
    assert W.WEMMVideo.RETURN_NAMES == ("text", "thinking")
    assert W.WEMMVideo.RETURN_TYPES == ("STRING", "STRING")

def test_run_requires_prompt_or_media():
    with pytest.raises(ValueError, match="prompt or media"):
        make_node().run(model="WeMM-Video-2B", system_prompt="", user_prompt="",
                        max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=50,
                        enable_thinking=False, fps=1.0, max_frames=4, total_pixels=262144,
                        gpu_layers=0, context_size=8192, threads=4)

def _patch_backends(monkeypatch, tmp_path, raw="bf16-out"):
    monkeypatch.setattr(W.model_manager, "ensure_downloaded",
        lambda name: tmp_path / name)
    monkeypatch.setattr(W.media_utils, "save_images", lambda t, d: [d / "i0.png"])
    monkeypatch.setattr(W.media_utils, "save_video", lambda t, d: d / "v.mp4")
    captured = {}
    class FakeTb:
        def infer(self, r): captured["kind"]="bf16"; captured["req"]=r; return raw
    class FakeGb:
        def infer(self, r): captured["kind"]="gguf"; captured["req"]=r; return raw
    monkeypatch.setattr(W, "TransformersBackend", lambda: FakeTb())
    monkeypatch.setattr(W, "GGUFBackend", lambda: FakeGb())
    return captured

def _run(node, **kw):
    args = dict(model="WeMM-Video-2B", system_prompt="s", user_prompt="q",
                max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=50,
                enable_thinking=False, fps=1.0, max_frames=4, total_pixels=262144,
                gpu_layers=0, context_size=8192, threads=4)
    args.update(kw)
    return node.run(**args)

def test_run_returns_text_and_thinking_slots(monkeypatch, tmp_path):
    node = make_node()
    _patch_backends(monkeypatch, tmp_path)
    import torch
    out = _run(node, images=torch.rand(1, 8, 8, 3))
    # ComfyUI 0.47 records history only for a ui payload, so both outputs
    # must ride in the ui dict and the result tuple, text first.
    assert out == {"ui": {"text": ("bf16-out",), "thinking": ("",)},
                   "result": ("bf16-out", "")}

def test_run_splits_thinking_tags(monkeypatch, tmp_path):
    node = make_node()
    raw = f"{OPEN}step by step...{CLOSE}\nFinal answer."
    _patch_backends(monkeypatch, tmp_path, raw=raw)
    out = _run(node)
    assert out["result"] == ("Final answer.", "step by step...")
    assert out["ui"]["text"] == ("Final answer.",)
    assert out["ui"]["thinking"] == ("step by step...",)

def test_run_unclosed_thinking_goes_to_thinking_slot(monkeypatch, tmp_path):
    # enable_thinking=True and the model never emits the closer: by contract
    # the whole output is reasoning, whatever its style.
    node = make_node()
    raw = "1. **整体氛围**：田园意境"
    _patch_backends(monkeypatch, tmp_path, raw=raw)
    out = _run(node, enable_thinking=True)
    assert out["result"] == ("", raw)
    assert out["ui"]["text"] == ("",)
    assert out["ui"]["thinking"] == (raw,)

def test_run_plain_answer_flag_off_stays_text(monkeypatch, tmp_path):
    node = make_node()
    _patch_backends(monkeypatch, tmp_path, raw="天空是蓝色的。")
    out = _run(node)  # enable_thinking defaults to False
    assert out["result"] == ("天空是蓝色的。", "")
    assert out["ui"]["thinking"] == ("",)

def test_run_short_closer_real_model_style(monkeypatch, tmp_path):
    # The real model closes with the short tag — the node must put the finished
    # description in text and the reasoning in thinking.
    node = make_node()
    raw = "1. **整体氛围**：田园意境" + chr(60) + "/" + "think" + chr(62) + "这是一段古风短视频。"
    _patch_backends(monkeypatch, tmp_path, raw=raw)
    out = _run(node, enable_thinking=True)
    assert out["result"] == ("这是一段古风短视频。", "1. **整体氛围**：田园意境")
    assert out["ui"]["text"] == ("这是一段古风短视频。",)
    assert out["ui"]["thinking"] == ("1. **整体氛围**：田园意境",)

def test_run_gguf_path_also_splits(monkeypatch, tmp_path):
    node = make_node()
    raw = f"{OPEN}gguf thinking{CLOSE} gguf answer "
    _patch_backends(monkeypatch, tmp_path, raw=raw)
    out = _run(node, model="WeMM-Video-2B-GGUF")
    assert out["result"] == ("gguf answer", "gguf thinking")

def test_run_auto_params_resolved(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 48 * GIB)
    monkeypatch.setattr(W, "_model_weight_bytes", lambda p: 4 * GIB)
    monkeypatch.setattr(W, "_kv_bytes", lambda p: 64 * 1024)
    _run(node, max_new_tokens=-1, fps=-1, max_frames=-1, total_pixels=-1)
    req = captured["req"]
    # Roomy card -> vendor defaults.
    assert (req.max_new_tokens, req.fps, req.max_frames, req.total_pixels) == (512, 1.0, 16, 262144)


def test_run_explicit_context_passthrough(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    _run(node, context_size=12288)
    assert captured["req"].context_size == 12288


def test_run_auto_context_resolved(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 48 * GIB)
    monkeypatch.setattr(W, "_model_weight_bytes", lambda p: 4 * GIB)
    monkeypatch.setattr(W, "_kv_bytes", lambda p: 64 * 1024)
    _run(node, context_size=-1)
    assert captured["req"].context_size == 4096


def test_run_auto_context_without_cuda(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 0)
    _run(node, model="WeMM-Video-2B-GGUF", gpu_layers=0,
         max_new_tokens=-1, fps=-1, max_frames=-1,
         total_pixels=-1, context_size=-1)
    req = captured["req"]
    assert captured["kind"] == "gguf"
    assert (req.max_new_tokens, req.fps, req.max_frames,
            req.total_pixels, req.context_size) == (512, 1.0, 16, 262144, 4096)


def test_run_cpu_only_gguf_ignores_gpu_budget(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 8 * GIB)
    # CPU-only GGUF weights do not occupy VRAM; this deliberately impossible
    # GPU weight estimate must therefore not reject the request.
    monkeypatch.setattr(W, "_model_weight_bytes", lambda p: 20 * GIB)
    _run(node, model="WeMM-Video-2B-GGUF", gpu_layers=0,
         max_new_tokens=-1, fps=-1, max_frames=-1,
         total_pixels=-1, context_size=-1)
    req = captured["req"]
    assert (req.max_new_tokens, req.fps, req.max_frames,
            req.total_pixels, req.context_size) == (512, 1.0, 16, 262144, 4096)


def test_transformers_context_auto_is_concrete(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 48 * GIB)
    monkeypatch.setattr(W, "_model_weight_bytes", lambda p: 4 * GIB)
    monkeypatch.setattr(W, "_kv_bytes", lambda p: 64 * 1024)
    _run(node, model="WeMM-Video-2B", context_size=-1)
    assert captured["kind"] == "bf16"
    assert captured["req"].context_size == 4096

def test_run_auto_params_clamped(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    # Budget = 1000 tokens of 64 KiB each, prompt "s q" ~ 0 tokens:
    # video 16f -> 2048 tokens, doesn't fit -> pixels scaled, frames halved
    # to 4 (512 tokens), then max_new_tokens clamped to 1000-512-8 = 480.
    budget = 1000 * 64 * 1024
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 8 * GIB)
    monkeypatch.setattr(W, "_model_weight_bytes",
                        lambda p: 8 * GIB - 3 * GIB - budget)
    monkeypatch.setattr(W, "_kv_bytes", lambda p: 64 * 1024)
    import torch
    # 16-frame 32x32 video: enough to trigger the video token model.
    vid = torch.rand(1, 16, 32, 32, 3)
    _run(node, max_new_tokens=-1, fps=-1, max_frames=-1, total_pixels=-1, video=vid)
    req = captured["req"]
    assert req.max_frames == 4
    assert req.total_pixels >= 32768
    assert req.max_new_tokens == 480
    assert 0 < req.fps <= 1.0

def test_run_no_cuda_falls_back_to_defaults(monkeypatch, tmp_path):
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 0)
    _run(node, max_new_tokens=-1, fps=-1, max_frames=-1, total_pixels=-1)
    req = captured["req"]
    assert (req.max_new_tokens, req.fps, req.max_frames, req.total_pixels) == (512, 1.0, 16, 262144)


def test_video_frame_count_tensor():
    # ComfyUI IMAGE/VIDEO tensors are [B, T, H, W, C]; T is index 1.
    import torch
    assert W._video_frame_count(torch.zeros(1, 16, 32, 32, 3)) == 16


def test_video_frame_count_wrapper_object():
    # LoadVideo hands the node a VideoFromFile object with no .shape — the
    # resolver must not crash and should fall back to the max_frames worst case.
    class VideoFromFile:
        path = "x.mp4"

    assert W._video_frame_count(VideoFromFile()) == 0
    assert W._video_frame_count(None) == 0


def test_run_auto_resolve_with_video_wrapper_object(monkeypatch, tmp_path):
    # Regression: LoadVideo passes a wrapper (no .shape); auto-resolve must
    # not raise AttributeError and must fall back to the max_frames cap.
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 8 * GIB)
    budget = 1000 * 64 * 1024
    monkeypatch.setattr(W, "_model_weight_bytes",
                        lambda p: 8 * GIB - 3 * GIB - budget)
    monkeypatch.setattr(W, "_kv_bytes", lambda p: 64 * 1024)

    class VideoFromFile:
        pass

    out = _run(node, max_new_tokens=-1, fps=-1, max_frames=-1, total_pixels=-1,
               video=VideoFromFile())
    req = captured["req"]
    # 16-frame worst case at 480p floor → 2048 tokens > budget 1000 → frames
    # collapse to the 4 floor and max_new_tokens is clamped to fit.
    assert req.max_frames == 4
    assert req.total_pixels >= 32768
    assert 64 <= req.max_new_tokens <= 512


def test_run_audio_only_auto_resolve(monkeypatch, tmp_path):
    # Regression (user workflow "WeMM-Video-反推歌曲提示词"): audio-only input
    # crashed _auto_resolve with "Boolean value of Tensor with more than one
    # value is ambiguous" — audio.get("waveform") is a torch Tensor and was
    # tested for truthiness. Any -1 param + audio input = crash.
    import torch
    node = make_node()
    captured = _patch_backends(monkeypatch, tmp_path)
    monkeypatch.setattr(W, "_gpu_total_bytes", lambda: 8 * GIB)
    monkeypatch.setattr(W, "_model_weight_bytes", lambda p: GIB)
    monkeypatch.setattr(W, "_kv_bytes", lambda p: 64 * 1024)
    # 10 s of stereo audio at 16 kHz, ComfyUI AUDIO dict shape [B, C, T].
    audio = {"waveform": torch.zeros(1, 2, 160000), "sample_rate": 16000}
    _run(node, max_new_tokens=-1, fps=-1, max_frames=-1, total_pixels=-1,
         audio=audio)
    req = captured["req"]
    # The audio was saved (real soundfile write) and handed to the backend...
    assert req.audio_path is not None
    assert Path(req.audio_path).name == "audio.wav"
    # ...and its length fed the auto-resolution without raising.
    assert req.context_size >= 4096
