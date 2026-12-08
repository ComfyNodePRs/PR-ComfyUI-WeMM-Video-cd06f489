import logging
import threading

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from backends.base import Backend, InferenceRequest

logger = logging.getLogger(__name__)

_cache: dict = {}
_LOCK = threading.Lock()

# The WeMM-Video remote code is only verified against transformers 5.2.x.
# Newer releases (observed: 5.25) silently corrupt generation output
# (garbled / whitespace-only tokens), so warn loudly on any other
# major.minor version.
_VERIFIED_TRANSFORMERS = (5, 2)
_warned_version = False


def _warn_if_unverified_transformers() -> None:
    """Warn once per process if the host transformers version is not the
    vendor-verified 5.2.x, whose generation internals the remote code
    expects."""
    global _warned_version
    if _warned_version:
        return
    _warned_version = True
    try:
        import transformers
    except Exception:
        return
    try:
        major, minor = (int(p) for p in transformers.__version__.split(".")[:2])
    except ValueError:
        return
    if (major, minor) != _VERIFIED_TRANSFORMERS:
        logger.warning(
            "[WeMM-Video] transformers %s detected; the WeMM-Video remote "
            "code is verified against 5.2.0 only. Newer versions (e.g. 5.25) "
            "can produce garbled output. Install the verified stack: "
            "pip install 'transformers==5.2.0'",
            transformers.__version__)


def _install_kernels_shim() -> None:
    """Neutralize a strict ``use_kernelized_func`` before WeMM remote code imports.

    WeMM-Video's ``modeling_wemm.py`` decorates a plain, undecorated
    ``apply_rotary_pos_emb`` with ``@use_kernelized_func``. Hosts that ship
    ``kernels >= 0.19`` (e.g. transformers 5.25) validate that the function
    was registered via ``@use_kernel_forward_from_hub`` and raise ``ValueError``
    at module-import time. Transformers' own fallback for a missing ``kernels``
    package is a no-op decorator, which is the behavior the model code was
    written and tested against. Idempotent: safe to call on every load.
    """
    try:
        import transformers.integrations as ti
    except Exception:
        return
    if getattr(getattr(ti, "use_kernelized_func", None), "_wemm_noop", False):
        return

    def noop_use_kernelized_func(*args, **kwargs):
        def decorator(cls):
            return cls
        return decorator

    noop_use_kernelized_func._wemm_noop = True
    ti.use_kernelized_func = noop_use_kernelized_func
    try:
        import transformers.integrations.hub_kernels as hk
    except Exception:
        return
    if not getattr(getattr(hk, "use_kernelized_func", None), "_wemm_noop", False):
        hk.use_kernelized_func = noop_use_kernelized_func


def _patch_wemm_remote_cache() -> None:
    """Add ``get_query_offset`` to WeMM's vendored cache class when missing.

    WeMM-Video's remote ``modeling_wemm.py`` defines ``Qwen3_5DynamicCache``
    as a bare class (no ``Cache`` base), written against transformers 5.2, so
    it lacks ``get_query_offset``. Hosts on newer transformers (5.25+) call
    ``cache.get_query_offset(layer_idx)`` from ``masking_utils`` and raise
    ``AttributeError`` without it. The standard semantics for non-MTP caches
    are simply ``get_seq_length(layer_idx)``. Scans imported remote modules;
    idempotent and a no-op when the class already defines the method.
    """
    import sys

    for mod in list(sys.modules.values()):
        cls = getattr(mod, "Qwen3_5DynamicCache", None)
        if cls is None or not isinstance(cls, type):
            continue
        if "get_query_offset" in cls.__dict__:
            continue

        def get_query_offset(self, layer_idx=0):
            return self.get_seq_length(layer_idx)

        setattr(cls, "get_query_offset", get_query_offset)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        text = str(exc).lower()
        return ("out of memory" in text or "outofmemory" in text
                or "cuda error: out of memory" in text)
    return False


class TransformersBackend(Backend):
    def _load(self, req: InferenceRequest) -> tuple:
        key = req.model_name
        cached = _cache.get(key)
        if cached is not None:
            return cached
        _warn_if_unverified_transformers()
        _install_kernels_shim()
        try:
            processor = self._load_class("AutoProcessor", req.model_path,
                                          trust_remote_code=True)
            model = self._load_class("AutoModelForImageTextToText", req.model_path,
                                     trust_remote_code=True,
                                     torch_dtype=torch.bfloat16,
                                     device_map="auto",
                                     # Disable post-load hub-kernelization: it downloads
                                     # community kernels from the hub (401 on mirrors) and
                                     # the WeMM modeling code is not kernels-compatible.
                                     use_kernels=False)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if _is_oom(exc):
                raise RuntimeError(
                    f"Out of memory loading {req.model_name}. "
                    "Free VRAM or pick a GGUF / smaller model.") from exc
            raise
        # device_map="auto" never raises when VRAM is short: accelerate
        # silently places whole modules on cpu/disk, and the FP8/vision paths
        # then crash deep inside generate with "Expected a cuda device, but
        # got: cpu". Detect the offload here and fail with the same clear OOM
        # message the explicit-OOM path above produces.
        device_map = getattr(model, "hf_device_map", None) or {}
        offloaded = sorted({d for d in device_map.values() if d in ("cpu", "disk")})
        if offloaded:
            del model  # release the offloaded weights (traceback would pin them)
            raise RuntimeError(
                f"Out of memory loading {req.model_name}: device_map=auto "
                f"placed {len(offloaded)} module(s) on {offloaded[0]}. "
                "Free VRAM or pick a GGUF / smaller model.")
        # The model load is what imports WeMM's remote code; patch the
        # vendored cache class before the first forward/generate runs.
        _patch_wemm_remote_cache()
        _cache[key] = (model, processor)
        return model, processor

    @staticmethod
    def _load_class(name: str, model_path, **load_kw):
        # Resolve the loader through the module namespace at call time so that
        # tests can monkeypatch tb.AutoProcessor / tb.AutoModelForImageTextToText.
        loader = globals()[name]
        # In production `loader` is a transformers auto-class exposing
        # `.from_pretrained`. In tests it may be monkeypatched with a plain
        # factory callable (`lambda **kw: ...`) that takes the same keyword
        # args, so fall back to calling it directly when no `from_pretrained`
        # is present. The model path is passed as a keyword so both forms work.
        if hasattr(loader, "from_pretrained"):
            return loader.from_pretrained(model_path, **load_kw)
        return loader(model_path=model_path, **load_kw)

    def _build_messages(self, req: InferenceRequest) -> list:
        messages = []
        if req.system_prompt:
            messages.append({"role": "system", "content": req.system_prompt})
        content = []
        for p in req.image_paths:
            content.append({"type": "image", "image": str(p)})
        if req.audio_path is not None and not req.use_video_audio:
            content.append({"type": "audio", "audio": str(req.audio_path)})
        if req.video_path is not None:
            vtype = "video_audio" if req.use_video_audio else "video"
            content.append({
                "type": vtype,
                "video": str(req.video_path),
                "fps": req.fps,
                "min_frames": 4,
                "max_frames": req.max_frames,
                "total_pixels": req.total_pixels,
            })
        content.append({"type": "text", "text": req.user_prompt})
        messages.append({"role": "user", "content": content})
        return messages

    def _evict(self, name: str) -> None:
        # Mutate the cache under the same lock that guards the
        # miss -> load -> cache-write sequence in infer(), so an evict
        # issued while another thread is mid-load is not silently lost.
        with _LOCK:
            _cache.pop(name, None)
        # empty_cache() is slow and does not touch the cache, so keep it
        # outside the lock.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def infer(self, req: InferenceRequest) -> str:
        with _LOCK:
            model, processor = self._load(req)
            messages = self._build_messages(req)
            inputs = processor.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=req.enable_thinking).to(model.device)
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=req.max_new_tokens,
                    do_sample=True,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k)
            new = out[0, inputs["input_ids"].shape[1]:]
            return processor.tokenizer.decode(new, skip_special_tokens=True)
