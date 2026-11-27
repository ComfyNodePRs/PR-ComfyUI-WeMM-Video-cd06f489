# WeMM-Video ComfyUI Plugin — Design

Date: 2026-11-26  
Status: Draft (pending approval)

## 1. Intent & Why

ComfyUI users need a single node to run Tencent WeMM-Video omni-modal models (text + image + audio + video → text) without leaving the ComfyUI workflow. The node auto-downloads model weights on first use, supports the 6 BF16 and GGUF checkpoints of the 2B/4B/9B family, and exposes the model's tunable parameters as node inputs.

## 2. Goals

- One ComfyUI node (`WEMMVideo`) that accepts IMAGE (batch), AUDIO, VIDEO, system prompt, user prompt, and inference params; outputs TEXT.
- Model selection via a COMBO dropdown listing 6 checkpoints:
  - `WeMM-Video-2B` (BF16), `WeMM-Video-4B` (BF16), `WeMM-Video-9B` (BF16)
  - `WeMM-Video-2B-GGUF`, `WeMM-Video-4B-GGUF`, `WeMM-Video-9B-GGUF`
- Auto-download to `<ComfyUI>/models/omni/<model_name>/` on first use; skip if already present.
- BF16: in-process inference via `transformers` (AutoModelForImageTextToText + AutoProcessor).
- GGUF: subprocess call to the `wemm-native` binary.
- Clear, actionable error messages when dependencies or binaries are missing.

## 3. Non-Goals / Anti-Goals

- **No FP8 / NVFP4 / AWQ support** in this version (requires patched vLLM server).
- **No 35B-A3B** MoE model (user did not request it).
- **No streaming / token-by-token output** — ComfyUI nodes return a complete result.
- **No model fine-tuning or LoRA loading.**
- **No multi-node graph** — this is a single inference node, not a pipeline of sub-nodes.
- **No Windows support** for GGUF path (native runtime builds on Linux only; document this).

## 4. Constraints

| Constraint | Detail |
|---|---|
| Runtime | Python 3.10+, Linux (GGUF), or Linux/Windows/macOS (BF16 only) |
| BF16 VRAM | 2B ≈ 5 GB, 4B ≈ 9 GB, 9B ≈ 18 GB (plus ComfyUI diffusion model) |
| GGUF binary | User must build `wemm-native` (CMake + C++17 + llama.cpp pinned rev) and have it on `PATH` or pass a path |
| Media limits | No hard count cap in-process; practical limit is context window size |
| ComfyUI version | Target ComfyUI ≥ 0.3.x (has native VIDEO and AUDIO types) |

## 5. Approaches Considered

| Approach | Pros | Cons | Verdict |
|---|---|---|---|
| **A – Hybrid (BF16 + GGUF + server)** | All 12 formats | Server mode adds complexity; FP8/NVFP4 need patched vLLM | Over-scoped for v1 |
| **B – Simple (BF16 + GGUF only)** ✅ | Covers in-process + subprocess; no external server; 6 models sufficient for most users | FP8/NVFP4 users must wait for v2 | **Chosen** |
| **C – Pure server (vLLM HTTP only)** | Uniform code path | Requires user to run a server even for BF16; defeats "auto-download + run" promise | Rejected |

## 6. Architecture

```
ComfyUI-WeMM-Video/
├── __init__.py                  # NODE_CLASS_MAPPINGS, import guard
├── wemm_video_node.py           # WEMMVideo class (ComfyUI node)
├── model_manager.py             # download, existence check, path resolution
├── media_utils.py               # ComfyUI tensors → temp files (PNG/WAV/MP4)
├── backends/
│   ├── __init__.py
│   ├── base.py                  # Backend protocol (infer → str)
│   ├── transformers_backend.py  # BF16 in-process
│   └── gguf_backend.py          # GGUF via wemm-native subprocess
├── requirements.txt
└── README.md
```

## 7. Node Interface

### Inputs

| Name | ComfyUI Type | Description |
|---|---|---|
| `model` | COMBO (6 options) | Which checkpoint to use |
| `images` | IMAGE (optional) | Batch tensor [B, H, W, C], float32 [0,1] |
| `audio` | AUDIO (optional) | {"waveform": Tensor, "sample_rate": int} |
| `video` | VIDEO (optional) | {"frames": Tensor [F,H,W,C], "fps": float} |
| `system_prompt` | STRING | System message (can be empty) |
| `user_prompt` | STRING | User question / instruction |
| `max_new_tokens` | INT (default 512, max 4096) | Generation length cap |
| `temperature` | FLOAT (default 0.7) | BF16 only; ignored for GGUF |
| `top_p` | FLOAT (default 0.9) | BF16 only |
| `top_k` | INT (default 50) | BF16 only |
| `enable_thinking` | BOOLEAN (default False) | Toggle thinking mode |
| `fps` | FLOAT (default 1.0) | Video frame sampling rate |
| `max_frames` | INT (default 16) | Max frames extracted from video |
| `total_pixels` | INT (default 262144) | Total pixel budget for video |
| `use_video_audio` | BOOLEAN (default False) | Pass video's own audio track to model |
| `gpu_layers` | INT (default 0) | GGUF: CUDA offload layers (-1 = auto) |
| `context_size` | INT (default 8192) | GGUF: context window |
| `threads` | INT (default 4) | GGUF: CPU threads |

### Outputs

| Name | Type | Description |
|---|---|---|
| `text` | TEXT (str) | Model's generated response |

### Validation Rules

- At least one of `images`, `audio`, `video`, or non-empty `user_prompt` must be provided.
- If `video` is provided, `use_video_audio=True` implies the audio track is included (no separate `--audio` for that video).
- No hard image count cap; actual limit is context window. If too many images cause OOM or context overflow, the model backend raises naturally.
- For GGUF: `wemm-native` must be on PATH or discoverable; otherwise raise with build instructions.

## 8. Model Management

### Directory Layout

```
<ComfyUI>/models/omni/
├── WeMM-Video-2B/              # full HF repo (BF16)
│   ├── config.json
│   ├── model-00001-of-0000X.safetensors
│   ├── ...
│   └── (processor files)
├── WeMM-Video-4B/
├── WeMM-Video-9B/
├── WeMM-Video-2B-GGUF/
│   ├── language.gguf
│   ├── mmproj.gguf
│   └── audio.gguf
├── WeMM-Video-4B-GGUF/
└── WeMM-Video-9B-GGUF/
```

### Download Logic

1. Resolve `<ComfyUI>/models/omni/` via `folder_paths.models_dir + "/omni"`.
2. If target subdir exists and contains expected files → use it (no download).
3. Otherwise, `huggingface_hub.snapshot_download(repo_id, local_dir=target)`.
   - BF16: full repo (all files).
   - GGUF: `allow_patterns=["*.gguf"]` (3 files).
4. Progress: log via ComfyUI's `print()` (shows in console). No in-UI progress bar for v1.
5. After download, verify expected files exist; raise if incomplete.

### In-Process Model Cache (BF16)

- Module-level dict: `_model_cache: dict[str, tuple[model, processor]]`.
- Key = model name (e.g. "WeMM-Video-2B").
- On first use: load with `dtype=torch.bfloat16`, `device_map="auto"`, `trust_remote_code=True`.
- On subsequent use with same model: reuse cached instance.
- On model switch: `del old_model; torch.cuda.empty_cache()` before loading new one.
- Thread safety: use a lock around load/infer (ComfyUI may queue multiple jobs).

## 9. BF16 Backend (transformers)

```python
# Pseudocode
processor = AutoProcessor.from_pretrained(local_path, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    local_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)

# Build messages
messages = []
if system_prompt:
    messages.append({"role": "system", "content": system_prompt})

content = []
# Images (up to 4)
for img in images_list:
    content.append({"type": "image", "image": img_path})
# Audio
if audio_path:
    content.append({"type": "audio", "audio": audio_path})
# Video
if video_path:
    vitem = {"type": "video", "video": video_path,
             "fps": fps, "min_frames": 4, "max_frames": max_frames,
             "total_pixels": total_pixels}
    if use_video_audio:
        vitem["type"] = "video_audio"
    content.append(vitem)
content.append({"type": "text", "text": user_prompt})
messages.append({"role": "user", "content": content})

inputs = processor.apply_chat_template(
    messages, tokenize=True, return_dict=True, return_tensors="pt",
    add_generation_prompt=True, enable_thinking=enable_thinking
).to(model.device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                         temperature=temperature, top_p=top_p, top_k=top_k,
                         do_sample=True)
result = processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
```

## 10. GGUF Backend (subprocess)

```python
# Pseudocode
runner = shutil.which("wemm-native") or env_var("WEMM_NATIVE_BIN")
if not runner:
    raise RuntimeError("wemm-native not found. Build instructions: ...")

output_json = tempdir / f"wemm_out_{uuid}.json"
cmd = [
    runner,
    "--model", str(model_dir / "language.gguf"),
    "--mmproj", str(model_dir / "mmproj.gguf"),
    "--audio-proj", str(model_dir / "audio.gguf"),
    "--audio-compute", "bf16",
    "--prompt", composed_prompt,       # system+user combined
    "--output", str(output_json),
    "--gpu-layers", str(gpu_layers),
    "--context", str(context_size),
    "--threads", str(threads),
    "--fps", str(fps),
    "--max-frames", str(max_frames),
    "--total-pixels", str(total_pixels),
    "--max-new-tokens", str(max_new_tokens),
]
for img in image_paths:
    cmd += ["--image", str(img)]
if audio_path:
    cmd += ["--audio", str(audio_path)]
if video_path:
    flag = "--video-audio" if use_video_audio else "--video"
    cmd += [flag, str(video_path)]

subprocess.run(cmd, check=True, capture_output=True, timeout=600)
result = json.loads(output_json.read_text())["output"]
```

### Prompt Composition for GGUF

The native runtime takes a single `--prompt` string. We compose:
```
[System]: {system_prompt}\n[User]: {user_prompt}
```
(if system_prompt is empty, just the user prompt).

Note: `enable_thinking` is not a CLI flag in `wemm-native`. For GGUF, thinking mode is not exposed in v1 (documented as a limitation).

## 11. Media Handling (ComfyUI → Files)

All media is written to a temp directory (per-invocation, cleaned up after):

| ComfyUI Type | Conversion | Temp Format |
|---|---|---|
| IMAGE [B,H,W,C] float32 [0,1] | Each frame → PIL → PNG | `.png` (up to 4) |
| AUDIO {"waveform": [C, T], "sample_rate": int} | torchaudio.save → WAV 16-bit PCM | `.wav` |
| VIDEO {"frames": [F,H,W,C], "fps": float} | imageio/ffmpeg → MP4 (H.264) | `.mp4` |

Video encoding: use `imageio[ffmpeg]` or fallback to `av` (PyAV). If neither is available, raise a clear import error.

## 12. Error Handling

| Situation | Behavior |
|---|---|
| Model not downloaded & download fails (network) | Raise `RuntimeError` with HF error details |
| BF16: torch/transformers not installed | Raise at import time with pip install hint |
| GGUF: `wemm-native` not found | Raise with build instructions (link to GitHub) |
| GGUF: subprocess timeout (10 min) | Raise with "model inference timed out" |
| Too many images (context overflow) | Backend raises naturally; propagate error to user |
| No media and empty user_prompt | Raise `ValueError("Provide at least a prompt or media input")` |
| OOM during BF16 load | Catch `torch.cuda.OutOfMemoryError`, suggest GGUF or smaller model |

## 13. Requirements (`requirements.txt`)

```
transformers>=5.2.0
accelerate>=1.0
huggingface_hub>=0.24
torch>=2.10
torchvision
torchcodec>=0.10
pillow
librosa
soundfile
scipy
requests
imageio[ffmpeg]
```

(GGUF path additionally requires the separately-built `wemm-native` binary — not a pip dependency.)

## 14. What's Left to the Builder

- Exact ComfyUI `INPUT_TYPES` / `RETURN_TYPES` / `NODE_CLASS_MAPPINGS` boilerplate.
- Whether to use `folder_paths.add_model_folder_path("omni", ...)` at import or assume the user has already created the folder (document both).
- Logging: use `print()` or ComfyUI's `server` logging API.
- Thread safety details (lock granularity).
- Temp file cleanup on exception (try/finally).
- Unit-test strategy (mock model loading, mock subprocess).
- README with setup instructions (BF16 + GGUF build steps).
