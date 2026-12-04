"""WeMM-Video ComfyUI node: validation, backend routing, and media pipeline."""

import tempfile
from pathlib import Path

import model_manager
import media_utils
from backends.base import InferenceRequest
from backends.gguf_backend import GGUFBackend
from backends.transformers_backend import TransformersBackend


class WEMMVideo:
    """ComfyUI node running WeMM-Video omni inference."""

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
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
                "max_new_tokens": ("INT", {"default": 512, "min": 1, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0}),
                "top_k": ("INT", {"default": 50, "min": 1}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "fps": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0}),
                "max_frames": ("INT", {"default": 16, "min": 1}),
                "total_pixels": ("INT", {"default": 262144}),
                "gpu_layers": ("INT", {"default": 0, "min": 0, "max": 999}),
                "context_size": ("INT", {"default": 8192}),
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
            text = backend.infer(req)
        finally:
            media_utils.clean_dir(tmp)
        # ComfyUI 0.47 only records history outputs and sends the "executed"
        # message when the node returns a ui payload, so the text must be
        # carried in both the ui dict and the result tuple.
        return {"ui": {"text": (text,)}, "result": (text,)}
