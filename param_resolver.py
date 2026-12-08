"""VRAM-aware auto-resolution for the WeMM-Video node's `-1` parameters.

`-1` on ``max_new_tokens`` / ``fps`` / ``max_frames`` / ``total_pixels`` /
``context_size`` means
"don't make me think": the resolver applies the stable vendor defaults and
only *reduces* the media settings when the card's total capacity cannot hold
weights + context. Explicit positive values always win and are passed through
untouched (an explicit setting that does not fit fails fast with a clear
error instead of an OOM mid-generation).

The module is pure Python (no torch): it takes byte/token numbers and returns
resolved values, so the whole policy is unit-testable.

Token model (matches the vendor's ``wemm_zip.py`` remote code):
- video: frames are grouped into temporal pairs (``FRAME_FACTOR=2``); the
  per-pair pixel budget is ``total_pixels / n_pairs``; tokens per pair are the
  pair pixels / 1024 (patch 16, spatial merge 2), clamped to the vendor
  per-frame bounds [128, 768] tokens/frame -> [256, 1536] per pair.
- image: pixels / 1024 per image.
- audio: ~25 tokens/second (whisper encoder rate after projection), clamped
  to [32, 2048].
- KV cache: 2 (K and V) * layers * kv_heads * head_dim * 2 bytes (bf16).
"""

# Vendor defaults (kept stable so results don't drift with free-VRAM noise).
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_FPS = 1.0
DEFAULT_MAX_FRAMES = 16
DEFAULT_TOTAL_PIXELS = 262144
DEFAULT_CONTEXT_SIZE = 8192

# Floors: below these the output/media quality is not worth producing.
MIN_MAX_NEW_TOKENS = 64
MIN_FPS = 0.1
MIN_MAX_FRAMES = 4
MIN_TOTAL_PIXELS = 32768
MIN_CONTEXT_SIZE = 4096

# Context sizing: leave room for chat-template/tokenizer-estimate variance,
# then align to a cache-friendly boundary.
CONTEXT_MARGIN_TOKENS = 512
CONTEXT_ALIGN = 128

# Fixed reservation for CUDA context, activations and encoder scratch.
OVERHEAD_BYTES = 3 * 1024 ** 3
# Safety margin so the last KV allocation does not land on the OOM boundary.
SAFETY_TOKENS = 8

# Visual token bounds (wemm_zip.py: VIDEO_MIN_TOKEN_NUM=128,
# VIDEO_MAX_TOKEN_NUM=768 per frame; x2 per temporal pair).
PAIR_TOKEN_MIN = 256
PAIR_TOKEN_MAX = 1536
PIXELS_PER_TOKEN = 1024

# Audio estimate.
AUDIO_TOKENS_PER_SEC = 25
AUDIO_TOKEN_MIN = 32
AUDIO_TOKEN_MAX = 2048

# Fallback when config.json cannot be parsed (9B-class value).
DEFAULT_KV_BYTES_PER_TOKEN = 128 * 1024


def _video_tokens(max_frames: int, total_pixels: int,
                  video_frames: int = 0) -> int:
    """Estimated visual tokens for a video at the given caps (worst case)."""
    nframes = max(MIN_MAX_FRAMES, int(max_frames))
    if video_frames > 0:
        nframes = min(nframes, max(MIN_MAX_FRAMES, int(video_frames)))
    n_pairs = (nframes + 1) // 2
    per_pair_px = total_pixels / n_pairs
    tokens_per_pair = min(PAIR_TOKEN_MAX,
                          max(PAIR_TOKEN_MIN, per_pair_px / PIXELS_PER_TOKEN))
    return int(n_pairs * tokens_per_pair)


def _media_tokens(has_video: bool, video_frames: int, image_pixels: int,
                  audio_seconds: float, max_frames: int, total_pixels: int):
    tokens = 0
    if has_video:
        tokens += _video_tokens(max_frames, total_pixels, video_frames)
    if image_pixels > 0:
        tokens += max(1, image_pixels // PIXELS_PER_TOKEN)
    if audio_seconds > 0:
        est = round(audio_seconds * AUDIO_TOKENS_PER_SEC)
        tokens += max(AUDIO_TOKEN_MIN, min(AUDIO_TOKEN_MAX, est))
    return tokens


def _align_context(tokens: int) -> int:
    aligned = ((int(tokens) + CONTEXT_ALIGN - 1) // CONTEXT_ALIGN) * CONTEXT_ALIGN
    return max(MIN_CONTEXT_SIZE, aligned)


def resolve_auto_params(*, max_new_tokens, fps, max_frames, total_pixels,
                        context_size,
                        model_bytes, device_total_bytes, kv_bytes_per_token,
                        prompt_tokens=0, video_frames=0, image_pixels=0,
                        audio_seconds=0.0) -> dict:
    """Resolve the five ``-1`` parameters.

    The original four parameters are resolved against the card's capacity.
    Context size is derived from the final request token count and does not
    require CUDA, which keeps GGUF CPU-only inference usable.
    """
    auto = [v == -1 for v in (max_new_tokens, fps, max_frames, total_pixels)]
    context_auto = context_size == -1
    mn = DEFAULT_MAX_NEW_TOKENS if auto[0] else int(max_new_tokens)
    fps_r = DEFAULT_FPS if auto[1] else float(fps)
    frames = DEFAULT_MAX_FRAMES if auto[2] else int(max_frames)
    pixels = DEFAULT_TOTAL_PIXELS if auto[3] else int(total_pixels)
    context = DEFAULT_CONTEXT_SIZE if context_auto else int(context_size)

    if not any(auto) and not context_auto:
        # Fully explicit: pass through, whatever the fit (backend OOM guard
        # is the user's backstop for deliberate over-commit).
        return {"max_new_tokens": mn, "fps": fps_r, "max_frames": frames,
                "total_pixels": pixels, "context_size": context}

    def current_input_tokens() -> int:
        return prompt_tokens + _media_tokens(
            has_video=video_frames > 0, video_frames=video_frames,
            image_pixels=image_pixels, audio_seconds=audio_seconds,
            max_frames=frames, total_pixels=pixels)

    if not any(auto):
        context = _align_context(
            current_input_tokens() + mn + CONTEXT_MARGIN_TOKENS + SAFETY_TOKENS)
        return {"max_new_tokens": mn, "fps": fps_r, "max_frames": frames,
                "total_pixels": pixels, "context_size": context}

    available = device_total_bytes - model_bytes - OVERHEAD_BYTES
    if available <= 0:
        raise ValueError(
            f"WeMM-Video model weights ({model_bytes / 2**30:.1f} GiB) plus "
            f"runtime overhead ({OVERHEAD_BYTES / 2**30:.0f} GiB) do not fit "
            f"in this {device_total_bytes / 2**30:.1f} GiB GPU. Use a smaller "
            f"or quantized model (e.g. the FP8 or GGUF variant), or a card "
            f"with more VRAM.")
    budget = available // kv_bytes_per_token

    def fits(input_tokens: int, generation: int) -> bool:
        return input_tokens + generation + SAFETY_TOKENS <= budget

    if fits(current_input_tokens(), mn):
        pass
    elif video_frames > 0 and auto[3]:
        # Scale the video pixel budget down proportionally (floor applied);
        # frames are untouched here because at the default caps they do not
        # change the token count.
        target = max(0, budget - prompt_tokens - mn - SAFETY_TOKENS)
        cur = _video_tokens(frames, pixels, video_frames)
        if cur > target > 0:
            pixels = max(MIN_TOTAL_PIXELS, int(pixels * target / cur))
        if not fits(current_input_tokens(), mn) and auto[2]:
            # Per-pair token floor means fewer frames now saves tokens:
            # halve the frame count down to the vendor min.
            while frames > MIN_MAX_FRAMES and not fits(current_input_tokens(), mn):
                frames = max(MIN_MAX_FRAMES, frames // 2)
    if not fits(current_input_tokens(), mn) and auto[0]:
        mn = max(0, budget - current_input_tokens() - SAFETY_TOKENS)
        if mn < MIN_MAX_NEW_TOKENS:
            raise ValueError(
                f"Not enough VRAM for generation: {budget} tokens available, "
                f"~{current_input_tokens()} needed for the prompt and media, "
                f"and at least {MIN_MAX_NEW_TOKENS} needed for the answer. "
                f"Use a smaller model, fewer/lower-resolution media, or a "
                f"card with more VRAM.")
        mn = min(mn, DEFAULT_MAX_NEW_TOKENS)
    if not fits(current_input_tokens(), mn):
        raise ValueError(
            f"The explicit settings (max_new_tokens={mn}, "
            f"max_frames={frames}, total_pixels={pixels}) leave no room for "
            f"generation on this {device_total_bytes / 2**30:.1f} GiB GPU "
            f"({budget} tokens available, ~{current_input_tokens()} used by "
            f"prompt and media). Lower the media settings or use -1 for "
            f"auto-resolution.")
    if context_auto:
        context = _align_context(
            current_input_tokens() + mn + CONTEXT_MARGIN_TOKENS + SAFETY_TOKENS)
    return {"max_new_tokens": mn, "fps": fps_r, "max_frames": frames,
            "total_pixels": pixels, "context_size": context}


def kv_bytes_per_token(config: dict) -> int:
    """KV-cache bytes per token for one sequence position.

    Prefers the nested ``text_config`` (qwen3_5-style configs); falls back to
    the documented 9B-class value when the shape cannot be determined.
    """
    t = config.get("text_config")
    if not isinstance(t, dict) or "num_hidden_layers" not in t:
        t = config
    try:
        layers = int(t["num_hidden_layers"])
        kv_heads = int(t["num_key_value_heads"])
        if "head_dim" in t:
            head_dim = int(t["head_dim"])
        else:
            # GQA: every head (Q or KV) shares head_dim = hidden / num_Q_heads.
            head_dim = int(t["hidden_size"]) // int(t["num_attention_heads"])
        return 2 * layers * kv_heads * head_dim * 2
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return DEFAULT_KV_BYTES_PER_TOKEN


def estimate_prompt_tokens(text: str) -> int:
    """Rough token count: CJK chars are ~1 token each, other text ~4 chars
    per token. A slight underestimate is covered by the safety margin."""
    if not text:
        return 0
    cjk = sum(1 for c in text
              if "\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf")
    return cjk + max(0, len(text) - cjk) // 4
