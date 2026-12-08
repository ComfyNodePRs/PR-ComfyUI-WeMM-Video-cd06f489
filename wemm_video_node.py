"""WeMM-Video ComfyUI node: validation, backend routing, and media pipeline."""

import json
import logging
import tempfile
from pathlib import Path

import torch

import model_manager
import media_utils
from backends.base import InferenceRequest
from backends.gguf_backend import GGUFBackend
from backends.transformers_backend import TransformersBackend
from param_resolver import (DEFAULT_CONTEXT_SIZE, DEFAULT_FPS, DEFAULT_MAX_FRAMES,
                            DEFAULT_MAX_NEW_TOKENS, DEFAULT_TOTAL_PIXELS,
                            estimate_prompt_tokens, kv_bytes_per_token,
                            resolve_auto_params)
from think_parser import split_thinking

logger = logging.getLogger(__name__)


def _gpu_total_bytes() -> int:
    """Total VRAM of the current CUDA device, 0 when CUDA is unavailable."""
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(
                torch.cuda.current_device()).total_memory
    except Exception as e:
        logger.warning("[WeMM-Video] could not query GPU size: %s", e)
    return 0


def _model_weight_bytes(model_path: Path) -> int:
    """On-disk weight size (safetensors only); stats, no file reads."""
    return sum(p.stat().st_size for p in Path(model_path).glob("*.safetensors"))


def _kv_bytes(model_path: Path) -> int:
    """KV-cache bytes per token, from the model's config.json (with fallback)."""
    try:
        cfg = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    return kv_bytes_per_token(cfg)


def _video_frame_count(video) -> int:
    """Frame count for token estimation; 0 when unknowable.

    ComfyUI IMAGE inputs are [B,H,W,C] tensors, but VIDEO inputs may arrive
    as wrapper objects (e.g. VideoFromFile from LoadVideo) without .shape —
    in that case the resolver falls back to the max_frames worst case.
    """
    shape = getattr(video, "shape", None)
    try:
        if shape is not None and len(shape) >= 2:
            return int(shape[1])
    except (TypeError, ValueError):
        pass
    return 0


def _auto_resolve(model, model_path, kind, gpu_layers, max_new_tokens, fps,
                  max_frames, total_pixels, context_size, system_prompt, user_prompt,
                  images, audio, video):
    """Resolve any -1 parameter against the card's capacity.

    Returns a concrete (max_new_tokens, fps, max_frames, total_pixels,
    context_size) tuple. Context auto-sizing is request-based and works
    without CUDA; the original four parameters need CUDA for VRAM sizing.
    """
    if not (max_new_tokens == -1 or fps == -1 or max_frames == -1
            or total_pixels == -1 or context_size == -1):
        return max_new_tokens, fps, max_frames, total_pixels, context_size
    # GGUF with zero offloaded layers is CPU-only even when CUDA exists.
    device_total = (0 if kind == "gguf" and gpu_layers == 0
                    else _gpu_total_bytes())
    if device_total <= 0:
        logger.warning(
            "[WeMM-Video] CUDA device info unavailable; using vendor "
            "defaults for VRAM-dependent -1 parameters")
        max_new_tokens = (DEFAULT_MAX_NEW_TOKENS if max_new_tokens == -1
                          else max_new_tokens)
        fps = DEFAULT_FPS if fps == -1 else fps
        max_frames = DEFAULT_MAX_FRAMES if max_frames == -1 else max_frames
        total_pixels = (DEFAULT_TOTAL_PIXELS if total_pixels == -1
                        else total_pixels)
    # Note: a video's own audio track is not counted in the token estimate
    # (its length is not knowable from the tensor); at realistic budgets this
    # is negligible against the SAFETY_TOKENS margin.
    video_frames = _video_frame_count(video)
    if video is not None and video_frames == 0:
        # Wrapper object with an unknown frame count: reserve the worst
        # case (the effective max_frames) so the budget is not overcommitted.
        video_frames = int(max_frames) if max_frames > 0 else DEFAULT_MAX_FRAMES
    resolved = resolve_auto_params(
        max_new_tokens=max_new_tokens, fps=fps, max_frames=max_frames,
        total_pixels=total_pixels, context_size=context_size,
        model_bytes=(_model_weight_bytes(model_path) if device_total > 0 else 0),
        device_total_bytes=device_total,
        kv_bytes_per_token=_kv_bytes(model_path),
        prompt_tokens=estimate_prompt_tokens(system_prompt + " " + user_prompt),
        video_frames=video_frames,
        image_pixels=(int(images.shape[0]) * int(images.shape[1]) *
                      int(images.shape[2])) if images is not None else 0,
        # NOTE: never test audio["waveform"] for truthiness — it is a torch
        # Tensor and bool() of a multi-element tensor raises. Use is-not-None.
        audio_seconds=(float(audio["waveform"].shape[-1]) /
                       float(audio["sample_rate"])
                       if isinstance(audio, dict)
                       and audio.get("waveform") is not None
                       and audio.get("sample_rate") else 0.0))
    logger.info("[WeMM-Video] auto params for %s: %s", model, resolved)
    return (resolved["max_new_tokens"], resolved["fps"],
            resolved["max_frames"], resolved["total_pixels"],
            resolved["context_size"])


class WEMMVideo:
    """ComfyUI node running WeMM-Video omni inference."""

    # "text" must stay at slot 0: saved workflows link by slot index, and
    # "thinking" is a new trailing slot so old links keep pointing at "text".
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "thinking")
    FUNCTION = "run"
    CATEGORY = "WeMM-Video"
    # Must be True: a workflow whose only result is this node's text would
    # otherwise be rejected by ComfyUI ("prompt has no outputs"), and setting
    # it lets the generated text surface in the UI results panel.
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("COMBO", {"options": sorted(model_manager.MODELS)}),
                "system_prompt": ("STRING", {"default": "", "multiline": True}),
                "user_prompt": ("STRING", {"default": "", "multiline": True}),
                # -1 = auto: vendor defaults, scaled down only if the card
                # cannot hold weights + context (see param_resolver).
                "max_new_tokens": ("INT", {"default": 512, "min": -1, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0}),
                "top_k": ("INT", {"default": 50, "min": 1}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "fps": ("FLOAT", {"default": 1.0, "min": -1.0, "max": 10.0}),
                "max_frames": ("INT", {"default": 16, "min": -1}),
                "total_pixels": ("INT", {"default": 262144, "min": -1}),
                "gpu_layers": ("INT", {"default": 0, "min": 0, "max": 999}),
                "context_size": ("INT", {"default": DEFAULT_CONTEXT_SIZE,
                                          "min": -1}),
                "threads": ("INT", {"default": 4, "min": 1}),
            },
            "optional": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "video": ("VIDEO",),
                "use_video_audio": ("BOOLEAN", {"default": False}),
            },
        }

    def run(self, model, system_prompt, user_prompt, max_new_tokens, temperature,
            top_p, top_k, enable_thinking, fps, max_frames, total_pixels,
            gpu_layers, context_size, threads,
            images=None, audio=None, video=None, use_video_audio=False):
        if not user_prompt.strip() and images is None and audio is None and video is None:
            raise ValueError("Provide at least a prompt or media input.")

        mpath = model_manager.ensure_downloaded(model)
        kind = model_manager.get_kind(model)
        max_new_tokens, fps, max_frames, total_pixels, context_size = _auto_resolve(
            model, mpath, kind, gpu_layers, max_new_tokens, fps, max_frames, total_pixels,
            context_size, system_prompt, user_prompt, images, audio, video)
        tmp = Path(tempfile.mkdtemp(prefix="wemm_"))
        try:
            image_paths = media_utils.save_images(images, tmp) if images is not None else []
            audio_path = media_utils.save_audio(audio, tmp) if audio is not None else None
            video_path = media_utils.save_video(video, tmp) if video is not None else None
            eff_video_audio = (use_video_audio and (video_path is not None)
                               and media_utils.has_video_audio(video))
            req = InferenceRequest(
                model_name=model,
                model_path=mpath,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_paths=image_paths,
                audio_path=audio_path,
                video_path=video_path,
                use_video_audio=eff_video_audio,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_thinking=enable_thinking,
                fps=fps,
                max_frames=max_frames,
                total_pixels=total_pixels,
                gpu_layers=gpu_layers,
                context_size=context_size,
                threads=threads,
            )
            backend = TransformersBackend() if kind == "bf16" else GGUFBackend()
            raw = backend.infer(req)
        finally:
            media_utils.clean_dir(tmp)
        thinking, text = split_thinking(raw, thinking_enabled=enable_thinking)
        # ComfyUI 0.47 only records history outputs and sends the "executed"
        # message when the node returns a ui payload, so both outputs must be
        # carried in both the ui dict and the result tuple.
        return {"ui": {"text": (text,), "thinking": (thinking,)},
                "result": (text, thinking)}
