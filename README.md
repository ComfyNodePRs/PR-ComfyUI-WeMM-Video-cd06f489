# ComfyUI-WeMM-Video

**English** · [中文](#中文)

A ComfyUI custom node for [Tencent WeMM-Video](https://github.com/Tencent/WeMM-Video) omni-modal inference:
give it a prompt plus optional images, audio and/or video, and it returns the model's answer as text —
with the model's reasoning separated into a second `thinking` output.

Available on the [Comfy Registry](https://registry.comfy.org): `comfy node install ComfyUI-WeMM-Video-Omni`.

---

## Example workflow

![Example workflow](docs/images/workflow-example.png)

A ready-to-load example ships with this repo:
[`workflow/wemm-video-analysis.json`](workflow/wemm-video-analysis.json).
Drag the file onto the ComfyUI canvas (or **Workflow → Open**) to load it:

1. **Load Video** — pick your own clip (the example points at the author's test video).
2. **WeMM-Video Inference** — runs `WeMM-Video-9B` with `enable_thinking = true` and a
   timeline-accurate description prompt.
3. Two **Preview as Text** nodes show the two outputs side by side:
   - `text` — the finished video description
   - `thinking` — the model's reasoning trace

### Audio example: reverse-engineer song prompts

![Song-prompt example workflow](docs/images/workflow-song-prompt.png)

[`workflow/wemm-video-song-prompt.json`](workflow/wemm-video-song-prompt.json) —
feed a song in and get structured tags plus lyrics back:
**Load Audio** → **WeMM-Video Inference** (`WeMM-Video-2B`, audio-only input) →
the model returns one JSON object (`track_type` / `style` / `lyrics`), which two
**Json Extract String** nodes split into separate previews. Replace the audio
file with your own track.

## Installation

1. Clone this repository into ComfyUI's `custom_nodes` directory:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ahkimkoo/ComfyUI-WeMM-Video.git
   ```

   Or install from the registry: `comfy node install ComfyUI-WeMM-Video-Omni` (or via ComfyUI-Manager).

2. Install the Python dependencies (in your ComfyUI virtualenv):

   ```bash
   pip install -r ComfyUI-WeMM-Video/requirements.txt
   ```

   The BF16 path needs a CUDA-capable GPU with enough VRAM for the model. The GGUF path runs on
   CPU or GPU via the `wemm-native` binary — see [GGUF usage](#gguf-usage).

3. Restart ComfyUI. The node appears under **WeMM-Video → WeMM-Video Inference**.

## Models

Eight models are supported. Each is downloaded automatically on first use.

| Model | Format | Source |
|---|---|---|
| `WeMM-Video-2B` | BF16 | `tencent/WeMM-Video-2B` |
| `WeMM-Video-4B` | BF16 | `tencent/WeMM-4B` — see note |
| `WeMM-Video-9B` | BF16 | `tencent/WeMM-Video-9B` |
| `WeMM-Video-9B-FP8` | FP8 (block 128) | `tencent/WeMM-Video-9B-FP8` |
| `WeMM-Video-4B-FP8` | FP8 (block 128) | `tencent/WeMM-Video-4B-FP8` |
| `WeMM-Video-2B-GGUF` | GGUF | `tencent/WeMM-Video-2B-GGUF` |
| `WeMM-Video-4B-GGUF` | GGUF | `tencent/WeMM-Video-4B-GGUF` |
| `WeMM-Video-9B-GGUF` | GGUF | `tencent/WeMM-Video-9B-GGUF` |

### Auto-download

Models are downloaded lazily: the first time you run the node with a given model, its files are
fetched from Hugging Face and stored under ComfyUI's models directory:

```
<ComfyUI>/models/omni/<ModelName>/
```

- BF16 models download the full repository.
- GGUF models download only the `*.gguf` files: `language.gguf`, `mmproj.gguf`, and `audio.gguf`
  must all be present, otherwise the run fails with a clear "Incomplete WeMM download" error.

You can pre-download a model by pointing `huggingface_hub` at the corresponding repo, or by
running the node once and letting it download.

## BF16 & FP8 usage

Pick a BF16 or FP8 model (`WeMM-Video-2B`, `WeMM-Video-4B`, `WeMM-Video-9B`, `WeMM-Video-9B-FP8`,
or `WeMM-Video-4B-FP8`) in the **model** field. The model is loaded with
`AutoModelForImageTextToText` in bfloat16 and cached, so only the first inference per model
session pays the load cost. FP8 variants keep their quantized layers in native FP8 dtype after
load (roughly half the weight memory of BF16).

For faster linear-attention and conv layers (~2x decode throughput on BF16), install the optional
fast-path dependencies listed in `requirements.txt` (`fla-core`, `causal-conv1d`). Note: use
`fla-core`, not the `flash-linear-attention` meta-package — the meta-package requires
transformers>=5.6.2, which conflicts with the pinned 5.2.0. Without these, the model falls back
to slower pure-torch implementations.

- `temperature`, `top_p`, and `top_k` control sampling (`do_sample` is always on).
- `enable_thinking` toggles the model's thinking mode.

## GGUF usage

GGUF models (`*-GGUF`) run through the external `wemm-native` inference binary instead of
transformers.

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

Add the build's `bin` directory to your `PATH`, or export `WEMM_NATIVE_BIN` pointing at the
binary, before starting ComfyUI.

### GGUF-only parameters

- `gpu_layers` — number of layers to offload to the GPU (`0` = CPU-only).
- `context_size` — context window size; `-1` sizes it automatically from the prompt, media, and
  generation budget (plus a safety margin).
- `threads` — CPU thread count.
- `fps`, `max_frames`, `total_pixels` — video sampling parameters.

## Node inputs

**Required**

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | COMBO | — | One of the eight model names above |
| `system_prompt` | STRING (multiline) | `""` | System message |
| `user_prompt` | STRING (multiline) | `""` | User message |
| `max_new_tokens` | INT | `512` | 1–4096; `-1` = automatic |
| `temperature` | FLOAT | `0.7` | 0.0–2.0 |
| `top_p` | FLOAT | `0.9` | 0.0–1.0 |
| `top_k` | INT | `50` | ≥ 1 |
| `enable_thinking` | BOOLEAN | `false` | Thinking-mode toggle (BF16/FP8 only — see Limitations) |
| `fps` | FLOAT | `1.0` | 0.1–10.0, video frame rate; `-1` = automatic |
| `max_frames` | INT | `16` | ≥ 1, max video frames sampled; `-1` = automatic |
| `total_pixels` | INT | `262144` | Total pixel budget for video frames; `-1` = automatic |
| `gpu_layers` | INT | `0` | 0–999, GGUF GPU offload layers |
| `context_size` | INT | `8192` | GGUF context size; `-1` = prompt + media + generation + 512-token margin, aligned to 128, minimum 4096 |
| `threads` | INT | `4` | GGUF CPU threads |

**Optional**

| Input | Type | Notes |
|---|---|---|
| `images` | IMAGE | One or more images (e.g. from a Batch Images node) |
| `audio` | AUDIO | Audio clip (e.g. from an Audio node) |
| `video` | VIDEO | Video clip |
| `use_video_audio` | BOOLEAN | `false` — if `true` and the video actually contains an audio track, the audio is taken from the video and the separate `audio` input is ignored |

The node requires at least a non-empty prompt or one media input; otherwise it raises an error.

## Outputs: `text` and `thinking`

The node returns two STRING outputs, in this order:

| Slot | Name | Content |
|---|---|---|
| 0 | `text` | The model's final answer |
| 1 | `thinking` | The model's reasoning trace (empty unless produced) |

How the split works:

- With `enable_thinking = true`, the chat template opens the assistant turn in thinking mode. The
  model writes its reasoning, closes that turn with its own closing tag, and then writes the
  answer. The node splits the raw generation on that tag: everything before it becomes `thinking`,
  everything after becomes `text`.
- If thinking mode is on but the model never emits the closing tag, the whole generation is
  treated as reasoning (`text` stays empty) rather than guessing at a boundary.
- With `enable_thinking = false` the model answers directly; `text` carries the answer and
  `thinking` stays empty.
- Slot order is stable: saved workflows that link by index keep pointing `text` at slot 0.

## Automatic parameters (`-1`)

`max_new_tokens`, `fps`, `max_frames`, `total_pixels`, and `context_size` accept `-1` for
automatic sizing. The node derives a budget from the actual prompt, media, and generation request
(and a safety margin) instead of you guessing frame counts or context windows. If the resolved
budget cannot fit, the node fails with a clear error up front instead of dying mid-generation.

## Limitations

- **No NVFP4 / AWQ.** BF16, FP8 (block 128, via transformers), and GGUF formats are supported.
- **FP8 speed depends on kernels.** The FP8 path needs Triton (or a downloadable CUTLASS kernel)
  for block-FP8 matmuls; the first request at each new prompt-length bucket pays a one-off JIT
  compile cost. On an exclusive GPU, warm FP8 throughput is roughly on par with BF16 — its main
  benefit is ~half the weight memory.
- **No thinking-mode toggle for GGUF.** `enable_thinking` only takes effect on BF16/FP8 models;
  the `wemm-native` binary runs GGUF inference in greedy mode.
- **GGUF sampling is greedy.** `temperature`, `top_p`, and `top_k` are ignored for GGUF models —
  generation is always greedy.

## Troubleshooting

- **"out of memory" / clear OOM error.** The node pre-checks whether the resolved budget fits and
  catches CUDA OOM with an actionable message. Options: use an FP8 variant (~half the weight
  memory), a smaller model, lower `max_frames`/`total_pixels`, or run GGUF on CPU with
  `gpu_layers = 0`.
- **Slow decode on BF16.** Install the fast-path deps (`fla-core==0.6.1`, `causal-conv1d==1.7.0`);
  without them the vendor remote code falls back to pure-torch kernels.
- **`causal-conv1d` build fails.** It compiles a CUDA extension and needs an `nvcc` matching your
  torch build. If GitHub is unreachable during the wheel probe, retry with
  `CAUSAL_CONV1D_FORCE_BUILD=TRUE`, or comment the line out — it is optional.
- **Garbled or truncated generation.** `transformers` is pinned to `5.2.0`; newer versions (e.g.
  5.25) silently corrupt WeMM output. Do not upgrade it inside your ComfyUI venv.
- **GGUF run says "Incomplete WeMM download".** Re-download the model so all three gguf files
  (`language.gguf`, `mmproj.gguf`, `audio.gguf`) are present under `models/omni/<ModelName>/`.

---

<a id="中文"></a>

## 中文

ComfyUI 自定义节点，用于 [腾讯 WeMM-Video](https://github.com/Tencent/WeMM-Video) 全模态推理：
输入提示词 + 可选的图片 / 音频 / 视频，输出模型的文本回答，并把模型的推理过程分离到第二个
`thinking` 输出槽。

也可通过 Comfy Registry 安装：`comfy node install ComfyUI-WeMM-Video-Omni`。

### 示例工作流

![示例工作流](docs/images/workflow-example.png)

仓库自带可直接加载的示例：[`workflow/wemm-video-analysis.json`](workflow/wemm-video-analysis.json)。
把文件拖进 ComfyUI 画布（或 **Workflow → Open**）即可：

1. **Load Video** — 换成你自己的视频（示例指向作者自己的测试视频）。
2. **WeMM-Video Inference** — 使用 `WeMM-Video-9B`、`enable_thinking = true`，附带一份按时间轴
   逐秒描述视频的提示词。
3. 两个 **Preview as Text** 节点分别展示两路输出：
   - `text` — 成品视频描述
   - `thinking` — 模型的推理过程

### 音频示例：反推歌曲提示词

![反推歌曲提示词示例工作流](docs/images/workflow-song-prompt.png)

[`workflow/wemm-video-song-prompt.json`](workflow/wemm-video-song-prompt.json) ——
输入一首歌，返回结构化标签与歌词：**加载音频** → **WeMM-Video Inference**
（`WeMM-Video-2B`，纯音频输入）→ 模型输出一个 JSON 对象
（`track_type` / `style` / `lyrics`），再由两个 **Json Extract String** 节点
拆成独立预览。把音频文件换成你自己的歌曲即可。

### 安装

1. 克隆到 ComfyUI 的 `custom_nodes` 目录：

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ahkimkoo/ComfyUI-WeMM-Video.git
   ```

   或从 registry 安装：`comfy node install ComfyUI-WeMM-Video-Omni`（也可通过 ComfyUI-Manager）。

2. 在 ComfyUI 的虚拟环境里安装依赖：

   ```bash
   pip install -r ComfyUI-WeMM-Video/requirements.txt
   ```

   BF16 路径需要 CUDA GPU 且显存足够；GGUF 路径通过 `wemm-native` 二进制在 CPU 或 GPU 上运行，
   见下文「GGUF 用法」。

3. 重启 ComfyUI。节点出现在 **WeMM-Video → WeMM-Video Inference**。

### 模型

共支持八个模型，首次使用时自动下载：

| 模型 | 格式 | 来源 |
|---|---|---|
| `WeMM-Video-2B` | BF16 | `tencent/WeMM-Video-2B` |
| `WeMM-Video-4B` | BF16 | `tencent/WeMM-4B` — 见注 |
| `WeMM-Video-9B` | BF16 | `tencent/WeMM-Video-9B` |
| `WeMM-Video-9B-FP8` | FP8（block 128） | `tencent/WeMM-Video-9B-FP8` |
| `WeMM-Video-4B-FP8` | FP8（block 128） | `tencent/WeMM-Video-4B-FP8` |
| `WeMM-Video-2B-GGUF` | GGUF | `tencent/WeMM-Video-2B-GGUF` |
| `WeMM-Video-4B-GGUF` | GGUF | `tencent/WeMM-Video-4B-GGUF` |
| `WeMM-Video-9B-GGUF` | GGUF | `tencent/WeMM-Video-9B-GGUF` |

模型懒加载：第一次用到某个模型时从 Hugging Face 拉取，存放在
`<ComfyUI>/models/omni/<ModelName>/`。BF16 下载完整仓库；GGUF 只下载 `*.gguf`，且
`language.gguf`、`mmproj.gguf`、`audio.gguf` 三个文件必须齐全，否则报
"Incomplete WeMM download" 错误。

### BF16 / FP8 用法

在 **model** 里选 BF16 或 FP8 模型。模型以 bfloat16 通过 `AutoModelForImageTextToText` 加载并缓存，
同一次会话中只有首次推理承担加载开销。FP8 变体加载后保持原生 FP8 dtype（权重显存约为 BF16 的一半）。

想要更快的 linear-attention / conv 层（BF16 下解码吞吐约 2 倍），安装 `requirements.txt` 里的可选
加速依赖（`fla-core`、`causal-conv1d`）。注意用 `fla-core` 而不是 `flash-linear-attention` 元包——
元包要求 transformers>=5.6.2，与锁定的 5.2.0 冲突。不装则回退到较慢的纯 torch 实现。

- `temperature`、`top_p`、`top_k` 控制采样（`do_sample` 始终开启）。
- `enable_thinking` 开关思考模式。

### GGUF 用法

GGUF 模型（`*-GGUF`）通过外部 `wemm-native` 推理二进制运行，不走 transformers。

构建：

```bash
git clone https://github.com/Tencent/WeMM-Video
cd WeMM-Video
python native/build.py
```

查找二进制顺序：1）`PATH` 中的 `wemm-native`；2）环境变量 `WEMM_NATIVE_BIN`。启动 ComfyUI 前配置好。

GGUF 专属参数：`gpu_layers`（GPU  offload 层数，0 = 纯 CPU）、`context_size`（上下文窗口，
`-1` 自动）、`threads`（CPU 线程数）、`fps` / `max_frames` / `total_pixels`（视频采样）。

### 节点输入

必选：`model`（八个模型之一）、`system_prompt`、`user_prompt`、`max_new_tokens`（默认 512，
`-1` 自动）、`temperature`、`top_p`、`top_k`、`enable_thinking`（仅 BF16/FP8 生效）、`fps`、
`max_frames`、`total_pixels`、`gpu_layers`、`context_size`（`-1` 自动）、`threads`。
可选媒体输入：`images`、`audio`、`video`；`use_video_audio` 为 true 且视频含音轨时自动使用视频内音轨。
至少需要一个非空提示词或一路媒体输入，否则报错。

### 输出：`text` 与 `thinking`

| 槽位 | 名称 | 内容 |
|---|---|---|
| 0 | `text` | 模型最终回答 |
| 1 | `thinking` | 模型推理过程（未产生时为空） |

切分逻辑：`enable_thinking = true` 时模板以思考模式开启助手轮；模型写完推理后用自带的闭合标签
收尾，再写答案。节点按该标签切分：之前进 `thinking`，之后进 `text`。若开了思考模式但模型始终
没写闭合标签，整段输出视为推理（`text` 留空），不做猜测切分。`enable_thinking = false` 时模型
直接作答，`thinking` 为空。槽位顺序固定：按索引连接的历史工作流不会错位。

### 自动参数（`-1`）

`max_new_tokens`、`fps`、`max_frames`、`total_pixels`、`context_size` 都支持 `-1` 自动取值：
节点根据实际提示词、媒体和生成预算（加安全裕量）推导，不用自己猜帧数或上下文窗口。预算放不下时
节点会提前给出清晰报错，而不是生成到一半崩掉。

### 限制

- 不支持 NVFP4 / AWQ；支持 BF16、FP8（block 128，走 transformers）、GGUF。
- FP8 速度依赖 Triton（或可下载的 CUTLASS kernel）做 block-FP8 matmul；每个新 prompt 长度桶的首次
  请求有一次性 JIT 编译开销。独占 GPU 上预热后的 FP8 吞吐与 BF16 大致相当，主要收益是权重显存减半。
- GGUF 无思考模式开关：`enable_thinking` 仅对 BF16/FP8 生效，`wemm-native` 以贪心模式推理。
- GGUF 采样为贪心：`temperature`、`top_p`、`top_k` 被忽略。

###  troubleshooting

- **显存不足 / OOM 报错。** 节点会预检查预算是否放得下，并捕获 CUDA OOM 给出可操作提示。办法：
  换 FP8（权重显存减半）、换小模型、调低 `max_frames` / `total_pixels`，或 GGUF 纯 CPU（`gpu_layers = 0`）。
- **BF16 解码慢。** 安装加速依赖（`fla-core==0.6.1`、`causal-conv1d==1.7.0`），否则 vendor 远程代码
  回退纯 torch kernel。
- **`causal-conv1d` 编译失败。** 它需要与 torch 匹配的 `nvcc`；GitHub 不可达导致 wheel 探测崩溃时，
  用 `CAUSAL_CONV1D_FORCE_BUILD=TRUE` 重试，或注释掉该行（可选依赖）。
- **输出乱码 / 截断。** `transformers` 锁定 `5.2.0`；更新版本（如 5.25）会静默损坏 WeMM 输出，
  不要在 ComfyUI venv 里升级它。
- **GGUF 报 "Incomplete WeMM download"。** 重新下载模型，确保 `models/omni/<ModelName>/` 下三个
  gguf 文件齐全。