# WeMM-Video ComfyUI Plugin — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single ComfyUI custom node (`WEMMVideo`) that runs Tencent WeMM-Video omni-modal models (image/audio/video/text → text), auto-downloads the chosen checkpoint to `models/omni/`, and routes BF16 models through in-process `transformers` and GGUF models through the `wemm-native` subprocess.

**Architecture:** One node class dispatches to one of two backends based on the selected model's `kind`. `model_manager` owns the model registry + auto-download. `media_utils` converts ComfyUI tensors (IMAGE/AUDIO/VIDEO) into temp files. `backends/` isolates the two inference engines behind a shared `InferenceRequest` dataclass. The plugin lives in `/home/user/project/ComfyUI-WeMM-Video` and is symlinked into `/app/comfyui/custom_nodes/`.

**Tech Stack:** Python 3.10+, `transformers>=5.2`, `accelerate`, `huggingface_hub`, `torch`, `pillow`, `soundfile`, `av` (PyAV, already a ComfyUI dep), `pytest`. GGUF path additionally requires the separately-built `wemm-native` binary on `PATH` (or `WEMM_NATIVE_BIN`).

**Spec:** `docs/superpowers/specs/2026-11-26-wemm-video-comfyui-design.md`

## Global Constraints

- Six selectable models only (no FP8/NVFP4/AWQ/35B-A3B):
  - `WeMM-Video-2B`, `WeMM-Video-4B`, `WeMM-Video-9B` → `kind="bf16"`, repo `tencent/WeMM-Video-<SIZE>`
  - `WeMM-Video-2B-GGUF`, `WeMM-Video-4B-GGUF`, `WeMM-Video-9B-GGUF` → `kind="gguf"`, repo `tencent/WeMM-Video-<SIZE>-GGUF`
- Model root dir: `<ComfyUI>/models/omni/<model_name>/`. ComfyUI lives at `/app/comfyui` → `/app/comfyui/models/omni/`.
- BF16 download = full repo via `snapshot_download(repo_id, local_dir=dir)`.
- GGUF download = `snapshot_download(repo_id, local_dir=dir, allow_patterns=["*.gguf"])`; the 3 required files are `language.gguf`, `mmproj.gguf`, `audio.gguf`.
- No hard image-count cap; context overflow is surfaced by the backend.
- BF16 dtype `torch.bfloat16`, `device_map="auto"`, `trust_remote_code=True`.
- GGUF `--audio-compute bf16`, `--batch 512` fixed; `--video-audio` and `--audio` are mutually exclusive.
- Node returns a single `STRING` output named `text`.
- All temp media + GGUF output files are written to a per-run temp dir and removed in a `finally` block.

## Review Focus

1. **Network failure during first auto-download** → node raises a clear `RuntimeError` containing the HF error, not a bare stack trace, and leaves no partial dir that later reads as "downloaded".
2. **`wemm-native` binary missing (GGUF model selected, binary not built/on PATH)** → actionable `RuntimeError` with build instructions + a link to the repo, raised *before* any subprocess attempt.
3. **GGUF subprocess times out** (long video/audio inference) → `RuntimeError("GGUF inference timed out")`, and the temp dir is still cleaned up.
4. **VIDEO input has no audio track but `use_video_audio=True`** → BF16 path falls back to frames-only `"video"` item; GGUF path uses `--video` (not `--video-audio`). No crash.
5. **BF16 CUDA OOM loading a large model (e.g. 9B)** → catch `torch.cuda.OutOfMemoryError`, raise a friendly message suggesting GGUF or a smaller model, and free the failed partial load.

---

### Task 1: Project scaffold + `model_manager` (registry, paths, auto-download)

**Files:**
- Create: `conftest.py` (project root)
- Create: `model_manager.py`
- Create: `tests/test_model_manager.py`
- Modify: (git init in `/home/user/project/ComfyUI-WeMM-Video`)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `MODELS: dict[str, dict]` — `name -> {"repo_id": str, "kind": "bf16"|"gguf"}` (exactly the 6 models above).
  - `REQUIRED_GGUF_FILES: list[str]` = `["language.gguf", "mmproj.gguf", "audio.gguf"]`.
  - `get_omni_dir() -> Path` — `<comfy>/models/omni`. Resolves ComfyUI root via `folder_paths.models_dir` when importable, else env `COMFYUI_MODELS_DIR`, else default `/app/comfyui/models`. Returns the `.../omni` Path (does **not** require the dir to exist yet).
  - `get_model_info(name: str) -> dict` — raises `KeyError` with the list of valid names if unknown.
  - `get_kind(name: str) -> str` — `"bf16"` or `"gguf"`.
  - `model_dir(name: str) -> Path` — `get_omni_dir() / name`.
  - `is_downloaded(name: str) -> bool` — bf16: `(model_dir/"config.json").is_file()`; gguf: all 3 `REQUIRED_GGUF_FILES` present.
  - `ensure_downloaded(name: str) -> Path` — if `is_downloaded` is False, call `huggingface_hub.snapshot_download` (full repo for bf16, `allow_patterns=["*.gguf"]` for gguf) into `model_dir(name)`; then verify expected files exist (reuse `is_downloaded`), raising `RuntimeError("Incomplete WeMM download: ...")` if not; returns `model_dir(name)`.

- [ ] **Step 1: Write the failing tests**

Create `conftest.py` at the **project root** (auto-loaded by pytest; also puts the root on `sys.path` so top-level imports resolve for all test files):
```python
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
```

Create `tests/test_model_manager.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_model_manager.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'model_manager'` (or `AttributeError` for missing names).

- [ ] **Step 3: Implement `model_manager.py`**

Import `huggingface_hub.snapshot_download` at module top as the name `snapshot_download` (so tests can monkeypatch `mm.snapshot_download`). Resolve the ComfyUI models dir through a single internal helper `_comfy_models_dir() -> Path` that tries `folder_paths.models_dir`, then env `COMFYUI_MODELS_DIR`, then `Path("/app/comfyui/models")`. `get_omni_dir` returns `_comfy_models_dir() / "omni"`. `ensure_downloaded` calls `snapshot_download(repo_id=..., local_dir=model_dir(name))` (plus `allow_patterns` for gguf) only when `is_downloaded` is False, then re-checks and raises `RuntimeError(f"Incomplete WeMM download: missing {missing}")` listing any missing file if still incomplete.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_model_manager.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/user/project/ComfyUI-WeMM-Video
git init -q 2>/dev/null || true
git add -A
git commit -m "feat: model_manager registry + auto-download to models/omni"
```

---

### Task 2: `media_utils` (ComfyUI tensors → temp files)

**Files:**
- Create: `media_utils.py`
- Create: `tests/test_media_utils.py`

**Interfaces:**
- Consumes: `torch`, `PIL`, `soundfile`, `av` (PyAV).
- Produces:
  - `save_images(images: torch.Tensor, out_dir: Path) -> list[Path]` — input `[B,H,W,C]` float in `[0,1]`; writes `img_0.png … img_{B-1}.png` into `out_dir`; returns the list of paths (may be empty if B==0).
  - `save_audio(audio: dict, out_dir: Path) -> Path` — input `{"waveform": [B,C,T] float, "sample_rate": int}`; squeezes the batch dim and writes 16-bit PCM `audio.wav`; returns the path.
  - `save_video(video, out_dir: Path) -> Path` — if `video` is a ComfyUI `VideoInput` (has a callable `save_to`), call `video.save_to(path)`; else if it's a dict with `"frames"` `[F,H,W,C]` and `"fps"`, encode with `av`. Writes `video.mp4`; returns the path.
  - `has_video_audio(video) -> bool` — True if the video carries an audio stream (VideoInput: `get_components().audio is not None`; dict form: `video.get("audio") is not None`). Returns False for a frames-only dict.
  - `clean_dir(path: Path) -> None` — `shutil.rmtree(path, ignore_errors=True)`.

- [ ] **Step 1: Write the failing tests**

```python
import torch
import numpy as np
from pathlib import Path
import media_utils as mu

def test_save_images_writes_one_png_per_frame(tmp_path):
    imgs = torch.rand(3, 8, 8, 3)
    paths = mu.save_images(imgs, tmp_path)
    assert len(paths) == 3 and all(p.suffix == ".png" and p.is_file() for p in paths)
    from PIL import Image
    arr = np.array(Image.open(paths[0]))
    assert arr.shape == (8, 8, 3)
    # value round-trip (PNG is lossless 8-bit)
    assert abs(arr[0,0,0].item() - round(imgs[0,0,0,0].item()*255)) <= 1

def test_save_images_empty_batch(tmp_path):
    assert mu.save_images(torch.zeros(0, 4, 4, 3), tmp_path) == []

def test_save_audio_writes_wav(tmp_path):
    sr = 16000
    wav = torch.zeros(1, 1, sr)  # 1s silence
    p = mu.save_audio({"waveform": wav, "sample_rate": sr}, tmp_path)
    import soundfile as sf
    data, rate = sf.read(p)
    assert rate == sr and data.shape[0] == sr

def test_has_video_audio_frames_only_dict():
    v = {"frames": torch.zeros(2, 4, 4, 3), "fps": 1.0}
    assert mu.has_video_audio(v) is False

def test_clean_dir_removes_tree(tmp_path):
    sub = tmp_path / "x"; sub.mkdir(); (sub / "f").write_text("z")
    mu.clean_dir(sub)
    assert not sub.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_media_utils.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'media_utils'`.

- [ ] **Step 3: Implement `media_utils.py`**

`save_images`: for each batch index, convert to `uint8` PIL via `np.round(t.numpy()*255).astype(uint8)` then `Image.fromarray(...).save(p)`. `save_audio`: `wf = audio["waveform"][0]` (squeeze batch); convert to float32 numpy; `sf.write(p, wf.cpu().numpy(), audio["sample_rate"], subtype="PCM_16")`. `save_video`: prefer `video.save_to(str(p))` when the object exposes it; otherwise build frames into `av` (open with H.264, format `"yuv420p"`, `fps` from the dict). `has_video_audio`: guard both forms, return False when no audio.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_media_utils.py -v`
Expected: all PASS. (If `av` is absent in the env, the dict-form video path is untested but the tests above still pass because they only exercise `has_video_audio` for the dict form.)

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: media_utils converts IMAGE/AUDIO/VIDEO to temp files"
```

---

### Task 3: `backends/base` + `gguf_backend` (command build + subprocess)

**Files:**
- Create: `backends/__init__.py`
- Create: `backends/base.py`
- Create: `backends/gguf_backend.py`
- Create: `tests/test_gguf_backend.py`

**Interfaces:**
- Consumes: `subprocess`, `shutil`, `json`, `tempfile`.
- Produces:
  - `backends.base.InferenceRequest` — `@dataclass` with fields (exact order/names):
    `model_name: str, model_path: Path, system_prompt: str, user_prompt: str, image_paths: list, audio_path, video_path, use_video_audio: bool, max_new_tokens: int, temperature: float, top_p: float, top_k: int, enable_thinking: bool, fps: float, max_frames: int, total_pixels: int, gpu_layers: int, context_size: int, threads: int`
    (`audio_path`/`video_path` default to `None`; `system_prompt` defaults `""`; `temperature=0.7, top_p=0.9, top_k=50, enable_thinking=False, fps=1.0, max_frames=16, total_pixels=262144, gpu_layers=0, context_size=8192, threads=4, max_new_tokens=512`.)
  - `backends.base.Backend` — `Protocol` with `def infer(self, req: "InferenceRequest") -> str`.
  - `backends.gguf_backend.find_runner() -> Optional[str]` — `shutil.which("wemm-native")` or value of env `WEMM_NATIVE_BIN` if that path is a file; else `None`.
  - `backends.gguf_backend.build_command(req, runner: str, output_path: Path) -> list[str]` — returns exactly:
    `[runner, "--model", model_path/language.gguf, "--mmproj", model_path/mmproj.gguf, "--audio-proj", model_path/audio.gguf, "--audio-compute", "bf16", "--system", req.system_prompt, "--prompt", req.user_prompt, "--output", str(output_path), "--gpu-layers", str(req.gpu_layers), "--context", str(req.context_size), "--batch", "512", "--threads", str(req.threads), "--fps", str(req.fps), "--max-frames", str(req.max_frames), "--total-pixels", str(req.total_pixels), "--max-new-tokens", str(req.max_new_tokens)]` plus, in order: one `["--image", str(p)]` pair per `req.image_paths`; then either `["--video-audio", str(req.video_path)]` (when `video_path` set **and** `use_video_audio`) or `["--video", str(req.video_path)]` (when `video_path` set and not `use_video_audio`); then one `["--audio", str(req.audio_path)]` (only when `audio_path` set **and** not `use_video_audio`).
  - `backends.gguf_backend.GGUFBackend` with `def infer(self, req) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
from pathlib import Path
import pytest
from backends.base import InferenceRequest
from backends.gguf_backend import build_command, GGUFBackend, find_runner

def req(**kw):
    base = dict(model_name="WeMM-Video-2B-GGUF",
                model_path=Path("/m"), user_prompt="hi",
                system_prompt="You are a helpful assistant.",
                image_paths=[], audio_path=None, video_path=None,
                use_video_audio=False, max_new_tokens=128)
    base.update(kw)
    return InferenceRequest(**base)

def test_command_images_and_video_audio():
    cmd = build_command(req(
        image_paths=[Path("/a.png"), Path("/b.png")],
        video_path=Path("/v.mp4"), use_video_audio=True),
        runner="/bin/wemm-native", output_path=Path("/o.json"))
    assert cmd[0] == "/bin/wemm-native"
    assert cmd[:4] == ["/bin/wemm-native", "--model", "/m/language.gguf", "--mmproj"]
    assert "--audio-proj" in cmd and "/m/audio.gguf" in cmd
    assert "--audio-compute" in cmd and "bf16" in cmd
    assert "--system" in cmd and "You are a helpful assistant." in cmd
    assert "--prompt" in cmd and "hi" in cmd
    assert "--batch" in cmd and "512" in cmd
    assert cmd.count("--image") == 2 and "/a.png" in cmd and "/b.png" in cmd
    assert "--video-audio" in cmd and "/v.mp4" in cmd
    assert "--audio" not in cmd          # video-audio forbids separate audio

def test_command_video_frames_only():
    cmd = build_command(req(video_path=Path("/v.mp4")),
        runner="w", output_path=Path("/o.json"))
    assert "--video" in cmd and "--video-audio" not in cmd

def test_command_separate_audio():
    cmd = build_command(req(audio_path=Path("/a.wav")),
        runner="w", output_path=Path("/o.json"))
    assert "--audio" in cmd and "/a.wav" in cmd

def test_infer_missing_runner_raises_with_hint(monkeypatch):
    monkeypatch.setenv("WEMM_NATIVE_BIN", "")
    monkeypatch.setattr("backends.gguf_backend.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="wemm-native"):
        GGUFBackend().infer(req())

def test_infer_reads_text_and_reports_error(tmp_path, monkeypatch):
    # Create a fake executable binary (the CLI is faked by mocking subprocess.run, but find_runner must find it)
    fake_bin = tmp_path / "fake-wemm-native"
    fake_bin.write_text('#!/bin/sh\nexit 0\n')
    fake_bin.chmod(0o755)
    monkeypatch.setenv("WEMM_NATIVE_BIN", str(fake_bin))
    import backends.gguf_backend as gb

    def fake_run(cmd, **kw):
        # Find the --output argument and simulate the binary writing the result there
        out_idx = cmd.index("--output")
        out_file = cmd[out_idx + 1]
        with open(out_file, "w") as f:
            f.write('{"status":"completed","text":"hello"}')
        class R:
            returncode = 0
        return R()

    monkeypatch.setattr(gb.subprocess, "run", fake_run)
    text = GGUFBackend().infer(req(user_prompt="hi"))
    assert text == "hello"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_gguf_backend.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'backends'`.

- [ ] **Step 3: Implement `backends/base.py` and `backends/gguf_backend.py`**

`base.py`: the `InferenceRequest` dataclass (with the defaults above) and the `Backend` Protocol. `gguf_backend.py`: `find_runner`, `build_command` exactly as specified (use `req.model_path / "language.gguf"` etc.), and `GGUFBackend.infer` which: (1) `runner = find_runner()`; if falsy raise `RuntimeError("wemm-native not found. Build it from the Tencent/WeMM-Video repo (native/build.py) and put its bin dir on PATH, or set WEMM_NATIVE_BIN."); (2) build a unique temp output path (`tempfile.mkdtemp` + `result.json`); (3) `build_command`; (4) `subprocess.run(cmd, timeout=600, capture_output=True, text=True)`; on `subprocess.TimeoutExpired` raise `RuntimeError("GGUF inference timed out")`; (5) if `returncode != 0`, parse `stdout` for `{"error": ...}` and raise `RuntimeError` with that message (fallback: include stderr tail); (6) `json.load` the output file and return `data["text"]`. Wrap temp file/dir cleanup in `finally`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_gguf_backend.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: InferenceRequest + GGUF backend (command build + subprocess)"
```

---

### Task 4: `transformers_backend` (BF16 in-process, cached)

**Files:**
- Create: `backends/transformers_backend.py`
- Create: `tests/test_transformers_backend.py`

**Interfaces:**
- Consumes: `torch`, `transformers.AutoModelForImageTextToText`, `transformers.AutoProcessor`, `threading.Lock`.
- Produces:
  - `backends.transformers_backend.TransformersBackend` with `def infer(self, req) -> str`.
  - module-level `_cache: dict[str, tuple]` and `_LOCK: threading.Lock`.
  - `TransformersBackend._load(req) -> tuple[model, processor]` — returns cached or loads `AutoProcessor`/`AutoModelForImageTextToText` from `req.model_path` with `trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"`.
  - `TransformersBackend._build_messages(req) -> list[dict]` — system message if `req.system_prompt` non-empty, then one user message whose `content` is a list of `{"type":...}` items in this order: images (`{"type":"image","image":str(p)}`) for each `image_paths`; audio (`{"type":"audio","audio":str(audio_path)}`) when set and not `use_video_audio`; video (`{"type":"video","video":str(video_path),"fps":fps,"min_frames":4,"max_frames":max_frames,"total_pixels":total_pixels}` or `{"type":"video_audio", ...}` when `use_video_audio`) when set; then `{"type":"text","text":user_prompt}`.
  - `TransformersBackend._evict(name)` — drop a cached entry and `torch.cuda.empty_cache()` if CUDA available.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_transformers_backend.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'backends.transformers_backend'`.

- [ ] **Step 3: Implement `backends/transformers_backend.py`**

`_build_messages` returns `list[dict]` per spec. `infer`: under `_LOCK`, `model, proc = self._load(req)` (cache key = `req.model_name`); `inputs = proc.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=req.enable_thinking).to(model.device)`; `with torch.inference_mode(): out = model.generate(**inputs, max_new_tokens=req.max_new_tokens, do_sample=True, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k)`; `new = out[0, inputs["input_ids"].shape[1]:]`; return `proc.tokenizer.decode(new, skip_special_tokens=True)`. `_load` catches `torch.cuda.OutOfMemoryError` and re-raises as `RuntimeError(f"Out of memory loading {req.model_name}. Free VRAM or pick a GGUF / smaller model.")`. Import `AutoModelForImageTextToText` and `AutoProcessor` at module top as those exact names so tests can monkeypatch them.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_transformers_backend.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: BF16 transformers backend with model cache + OOM handling"
```

---

### Task 5: `WEMMVideo` node (validation, routing, media pipeline)

**Files:**
- Create: `wemm_video_node.py`
- Create: `tests/test_node.py`

**Interfaces:**
- Consumes: `model_manager`, `media_utils`, `backends.base.InferenceRequest`, `backends.gguf_backend.GGUFBackend`, `backends.transformers_backend.TransformersBackend`.
- Produces:
  - `wemm_video_node.WEMMVideo` with:
    - `RETURN_TYPES = ("STRING",)`, `RETURN_NAMES = ("text",)`, `FUNCTION = "run"`, `CATEGORY = "WeMM-Video"`, `OUTPUT_NODE = False`.
    - `INPUT_TYPES` — `required`: `model` (`COMBO`, options = `sorted(model_manager.MODELS)`), `system_prompt` (`STRING`), `user_prompt` (`STRING`), `max_new_tokens` (`INT`, default 512, min 1, max 4096), `temperature` (`FLOAT`, default 0.7, 0–2), `top_p` (`FLOAT`, default 0.9, 0–1), `top_k` (`INT`, default 50, min 1), `enable_thinking` (`BOOLEAN`), `fps` (`FLOAT`, default 1.0, 0.1–10), `max_frames` (`INT`, default 16, min 1), `total_pixels` (`INT`, default 262144), `gpu_layers` (`INT`, default 0, min 0, max 999), `context_size` (`INT`, default 8192), `threads` (`INT`, default 4, min 1). `optional`: `images` (`IMAGE`), `audio` (`AUDIO`), `video` (`VIDEO`), `use_video_audio` (`BOOLEAN`, default False).
    - `run(self, model, system_prompt, user_prompt, max_new_tokens, temperature, top_p, top_k, enable_thinking, fps, max_frames, total_pixels, gpu_layers, context_size, threads, images=None, audio=None, video=None, use_video_audio=False) -> tuple[str]` — returns `(text,)`.

- [ ] **Step 1: Write the failing tests**

```python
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
    assert out == ("bf16-out",) and captured["kind"] == "bf16"
    assert captured["req"].user_prompt == "q" and captured["req"].image_paths
    out2 = node.run(model="WeMM-Video-2B-GGUF", system_prompt="s", user_prompt="q",
                    max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=50,
                    enable_thinking=False, fps=1.0, max_frames=4, total_pixels=262144,
                    gpu_layers=0, context_size=8192, threads=4)
    assert out2 == ("gguf-out",) and captured["kind"] == "gguf"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_node.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'wemm_video_node'`.

- [ ] **Step 3: Implement `wemm_video_node.py`**

`run`: (1) if not `user_prompt.strip()` and `images is None and audio is None and video is None`: `raise ValueError("Provide at least a prompt or a media input.")`. (2) `mpath = model_manager.ensure_downloaded(model)`; `kind = model_manager.get_kind(model)`. (3) `tmp = tempfile.mkdtemp(prefix="wemm_")`. In `try:` (4) convert media: `image_paths = media_utils.save_images(images, tmp) if images is not None else []`; `audio_path = media_utils.save_audio(audio, tmp) if audio is not None else None`; for video: `video_path = media_utils.save_video(video, tmp) if video is not None else None`, and `eff_video_audio = use_video_audio and (video_path is not None) and media_utils.has_video_audio(video)`. (5) build `InferenceRequest(model_name=model, model_path=mpath, system_prompt=system_prompt, user_prompt=user_prompt, image_paths=image_paths, audio_path=audio_path, video_path=video_path, use_video_audio=eff_video_audio, max_new_tokens=..., temperature=..., top_p=..., top_k=..., enable_thinking=..., fps=..., max_frames=..., total_pixels=..., gpu_layers=..., context_size=..., threads=...)`. (6) `backend = TransformersBackend() if kind == "bf16" else GGUFBackend()`. (7) `text = backend.infer(req)`. In `finally:` `media_utils.clean_dir(tmp)`. Return `(text,)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_node.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: WEMMVideo node with validation, routing, media pipeline"
```

---

### Task 6: Packaging (`__init__` guard, `requirements.txt`, README) + symlink + full suite

**Files:**
- Create: `__init__.py`
- Create: `requirements.txt`
- Create: `README.md`
- Create: symlink `/app/comfyui/custom_nodes/ComfyUI-WeMM-Video` → `/home/user/project/ComfyUI-WeMM-Video`
- Create: `tests/test_init_guard.py`

**Interfaces:**
- Consumes: `wemm_video_node.WEMMVideo`, `logging`.
- Produces:
  - `__init__.py` exports `NODE_CLASS_MAPPINGS = {"WEMMVideo": WEMMVideo}`, `NODE_DISPLAY_NAME_MAPPINGS = {"WEMMVideo": "WeMM-Video Inference"}`, and `__all__`.
  - `requirements.txt` with: `transformers>=5.2`, `accelerate>=1.0`, `huggingface_hub>=0.24`, `torch>=2.10`, `torchvision`, `pillow`, `soundfile`, `av`, `scipy`, `numpy`, `requests`, `pytest` (dev).
  - `README.md` — setup (install deps), the 6 models, model auto-download to `models/omni`, BF16 usage, GGUF usage incl. the `native/build.py` build steps + `PATH`/`WEMM_NATIVE_BIN`, input/param reference, and the limitations (no FP8/NVFP4/AWQ, no thinking-mode for GGUF).

**Import style (applies to all module files):** use **top-level absolute imports** — `import model_manager`, `import media_utils`, `from backends.base import InferenceRequest`, `from backends.gguf_backend import GGUFBackend`, `from backends.transformers_backend import TransformersBackend`, `from wemm_video_node import WEMMVideo`. ComfyUI adds each custom-node directory to `sys.path` before importing its `__init__.py`, so these resolve at runtime; and tests put the project root on `sys.path`, so they resolve in tests too. (The folder name has a hyphen, so the package itself is never imported by name — only its top-level modules are.)

- [ ] **Step 1: Write the failing test**

`tests/test_init_guard.py`:
```python
import importlib.util, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

def _load_init():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("wemm_init", ROOT / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_init_exposes_mappings():
    mod = _load_init()
    assert mod.NODE_CLASS_MAPPINGS["WEMMVideo"].FUNCTION == "run"
    assert mod.NODE_DISPLAY_NAME_MAPPINGS["WEMMVideo"] == "WeMM-Video Inference"

def test_node_class_is_wemmvideo():
    mod = _load_init()
    from wemm_video_node import WEMMVideo
    assert mod.NODE_CLASS_MAPPINGS["WEMMVideo"] is WEMMVideo
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_init_guard.py -v`
Expected: FAIL — `FileNotFoundError`/`ModuleNotFoundError` because `__init__.py` (or `wemm_video_node.py`) does not exist yet.

- [ ] **Step 3: Implement `__init__.py`, `requirements.txt`, `README.md`**

`__init__.py` (top-level import of `wemm_video_node`, wrapped so a missing heavy dep degrades to an empty registry + warning instead of crashing ComfyUI):
```python
import logging
try:
    from wemm_video_node import WEMMVideo
    NODE_CLASS_MAPPINGS = {"WEMMVideo": WEMMVideo}
    NODE_DISPLAY_NAME_MAPPINGS = {"WEMMVideo": "WeMM-Video Inference"}
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
except Exception as e:
    logging.warning(f"[ComfyUI-WeMM-Video] Failed to load node: {e}")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}
```
Write `requirements.txt` and `README.md` per the interface above.

- [ ] **Step 4: Create the ComfyUI symlink**

Run:
```bash
ln -sfn /home/user/project/ComfyUI-WeMM-Video /app/comfyui/custom_nodes/ComfyUI-WeMM-Video
ls -la /app/comfyui/custom_nodes/ComfyUI-WeMM-Video
```
Expected: a symlink entry pointing at `/home/user/project/ComfyUI-WeMM-Video`.

- [ ] **Step 5: Run the full test suite**

Run: `cd /home/user/project/ComfyUI-WeMM-Video && python -m pytest -v`
Expected: all tests across `tests/` PASS.

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: packaging, README, requirements + ComfyUI symlink"
```

---

## Notes for the executor

- The ComfyUI install is at `/app/comfyui`; do not modify it except to create the single symlink in `custom_nodes/`.
- `models/omni` is created lazily at download time by `snapshot_download(local_dir=...)`; do not pre-create it.
- Tests must run from the project root so `model_manager`, `media_utils`, `backends`, and `wemm_video_node` import as top-level modules; `tests/conftest.py` may add the project root to `sys.path`.
- Do not add an image-count cap; leave overflow to the backends.
- `wemm-native` is not expected to be built in this environment — GGUF inference tests must use the fake runner, never the real binary.
