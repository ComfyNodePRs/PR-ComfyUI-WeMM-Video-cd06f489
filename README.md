# ComfyUI-WeMM-Video

A ComfyUI custom node that runs [Tencent WeMM-Video](https://github.com/Tencent/WeMM-Video) omni-modal inference: give it a prompt plus optional images, audio and/or video, and it returns the model's text response.

## Installation

1. Clone this repository into ComfyUI's `custom_nodes` directory:

   ```bash
   cd ComfyUI/custom_nodes
   git clone <repo-url> ComfyUI-WeMM-Video
   ```

2. Install the Python dependencies (in your ComfyUI virtualenv):

   ```bash
   pip install -r ComfyUI-WeMM-Video/requirements.txt
   ```

   The BF16 path needs a CUDA-capable GPU with enough VRAM for the model. The GGUF path runs on CPU or GPU via the `wemm-native` binary — see [GGUF usage](#gguf-usage).

3. Restart ComfyUI. The node appears under **WeMM-Video → WeMM-Video Inference**.

## Models

Six models are supported. Each is downloaded automatically on first use.

| Model | Format | Source |
|---|---|---|
| `WeMM-Video-2B` | BF16 | `tencent/WeMM-Video-2B` |
| `WeMM-Video-4B` | BF16 | `tencent/WeMM-4B` — see note |
| `WeMM-Video-9B` | BF16 | `tencent/WeMM-Video-9B` |
| `WeMM-Video-2B-GGUF` | GGUF | `tencent/WeMM-Video-2B-GGUF` |
| `WeMM-Video-4B-GGUF` | GGUF | `tencent/WeMM-Video-4B-GGUF` |
| `WeMM-Video-9B-GGUF` | GGUF | `tencent/WeMM-Video-9B-GGUF` |

### Auto-download

Models are downloaded lazily: the first time you run the node with a given model, its files are fetched from Hugging Face and stored under ComfyUI's models directory:

```
<ComfyUI>/models/omni/<ModelName>/
```

- BF16 models download the full repository.
- GGUF models download only the `*.gguf` files: `language.gguf`, `mmproj.gguf`, and `audio.gguf` must all be present, otherwise the run fails with a clear "Incomplete WeMM download" error.

You can pre-download a model by pointing `huggingface_hub` at the corresponding repo, or by running the node once and letting it download.

## BF16 usage

Pick a BF16 model (`WeMM-Video-2B`, `WeMM-Video-4B`, or `WeMM-Video-9B`) in the **model** field. The model is loaded with `AutoModelForImageTextToText` in bfloat16 and is cached, so only the first inference per model session pays the load cost.

- `temperature`, `top_p`, and `top_k` control sampling (`do_sample` is always on).
- `enable_thinking` toggles the model's thinking mode.

## GGUF usage

GGUF models (`*-GGUF`) run through the external `wemm-native` inference binary instead of transformers.

### Building `wemm-native`

Build it from the Tencent/WeMM-Video repository:

```bash
git clone https://github.com/Tencent/WeMM-Video
cd WeMM-Video
python native/build.py
```

The build produces the `wemm-native` executable (see the repo's `native/` directory for details).

### Locating the binary

The node finds the runner in this order:

1. `wemm-native` on your `PATH`.
2. The `WEMM_NATIVE_BIN` environment variable, if it points to an existing file.

Add the build's `bin` directory to your `PATH`, or export `WEMM_NATIVE_BIN` pointing at the binary, before starting ComfyUI.

### GGUF-only parameters

- `gpu_layers` — number of layers to offload to the GPU (`0` = CPU-only).
- `context_size` — context window size.
- `threads` — CPU thread count.
- `fps`, `max_frames`, `total_pixels` — video sampling parameters.

## Node inputs

**Required**

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | COMBO | — | One of the six model names above |
| `system_prompt` | STRING (multiline) | `""` | System message |
| `user_prompt` | STRING (multiline) | `""` | User message |
| `max_new_tokens` | INT | `512` | 1–4096 |
| `temperature` | FLOAT | `0.7` | 0.0–2.0 |
| `top_p` | FLOAT | `0.9` | 0.0–1.0 |
| `top_k` | INT | `50` | ≥ 1 |
| `enable_thinking` | BOOLEAN | `false` | Thinking-mode toggle (BF16 only — see Limitations) |
| `fps` | FLOAT | `1.0` | 0.1–10.0, video frame rate |
| `max_frames` | INT | `16` | ≥ 1, max video frames sampled |
| `total_pixels` | INT | `262144` | Total pixel budget for video frames |
| `gpu_layers` | INT | `0` | 0–999, GGUF GPU offload layers |
| `context_size` | INT | `8192` | GGUF context size |
| `threads` | INT | `4` | GGUF CPU threads |

**Optional**

| Input | Type | Notes |
|---|---|---|
| `images` | IMAGE | One or more images (e.g. from a Batch Images node) |
| `audio` | AUDIO | Audio clip (e.g. from an Audio node) |
| `video` | VIDEO | Video clip |
| `use_video_audio` | BOOLEAN | `false` — if `true` and the video actually contains an audio track, the audio is taken from the video and the separate `audio` input is ignored |

The node requires at least a non-empty prompt or one media input; otherwise it raises an error.

**Output:** `text` (STRING) — the model's generated response.

## Limitations

- **No FP8 / NVFP4 / AWQ.** Only BF16 and GGUF formats are supported.
- **No thinking-mode toggle for GGUF.** `enable_thinking` only takes effect on BF16 models; the `wemm-native` binary runs GGUF inference in greedy mode.
- **GGUF sampling is greedy.** `temperature`, `top_p`, and `top_k` are ignored for GGUF models — generation is always greedy.
