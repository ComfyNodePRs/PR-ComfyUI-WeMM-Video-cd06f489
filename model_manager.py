"""Model registry, path resolution, and auto-download for WeMM-Video models."""

import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS: dict[str, dict] = {
    "WeMM-Video-2B": {"repo_id": "tencent/WeMM-Video-2B", "kind": "bf16"},
    "WeMM-Video-4B": {"repo_id": "tencent/WeMM-Video-4B", "kind": "bf16"},
    "WeMM-Video-9B": {"repo_id": "tencent/WeMM-Video-9B", "kind": "bf16"},
    # FP8 Block128 variant: ~13.1 GiB single-file weights (vs 19.6 GiB bf16).
    # Loaded by the same transformers path (kind "bf16" = transformers backend);
    # quantized layers keep native FP8 dtype after load. Vendor-verified with
    # transformers 5.2.0 on a single L20.
    "WeMM-Video-9B-FP8": {"repo_id": "tencent/WeMM-Video-9B-FP8", "kind": "bf16"},
    "WeMM-Video-4B-FP8": {"repo_id": "tencent/WeMM-Video-4B-FP8", "kind": "bf16"},
    "WeMM-Video-2B-GGUF": {"repo_id": "tencent/WeMM-Video-2B-GGUF", "kind": "gguf"},
    "WeMM-Video-4B-GGUF": {"repo_id": "tencent/WeMM-Video-4B-GGUF", "kind": "gguf"},
    "WeMM-Video-9B-GGUF": {"repo_id": "tencent/WeMM-Video-9B-GGUF", "kind": "gguf"},
}

REQUIRED_GGUF_FILES: list[str] = ["language.gguf", "mmproj.gguf", "audio.gguf"]


def _comfy_models_dir() -> Path:
    try:
        import folder_paths

        return Path(folder_paths.models_dir)
    except ImportError:
        pass
    env = os.environ.get("COMFYUI_MODELS_DIR")
    if env:
        return Path(env)
    return Path("/app/comfyui/models")


def get_omni_dir() -> Path:
    return _comfy_models_dir() / "omni"


def get_model_info(name: str) -> dict:
    if name not in MODELS:
        raise KeyError(f"Unknown WeMM model {name!r}; valid names: {sorted(MODELS)}")
    return MODELS[name]


def get_kind(name: str) -> str:
    return get_model_info(name)["kind"]


def model_dir(name: str) -> Path:
    return get_omni_dir() / name


def _bf16_missing_files(d: Path) -> list[str]:
    """Expected files for a bf16 checkpoint that are absent (or unreadable).

    A half-finished HF download (e.g. an ENOSPC abort) leaves config.json in
    place while the big weight shards are missing, so config.json alone must
    not count as "downloaded": every shard named in the safetensors index
    must exist.
    """
    if not (d / "config.json").is_file():
        return ["config.json"]
    index = d / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text()).get("weight_map", {})
        except (ValueError, OSError):
            return ["model.safetensors.index.json (unparseable)"]
        return sorted(shard for shard in set(weight_map.values())
                      if not (d / shard).is_file())
    if not any(d.glob("*.safetensors")):
        return ["*.safetensors"]
    return []


def is_downloaded(name: str) -> bool:
    d = model_dir(name)
    if get_kind(name) == "bf16":
        return not _bf16_missing_files(d)
    return all((d / f).is_file() for f in REQUIRED_GGUF_FILES)


def ensure_downloaded(name: str) -> Path:
    d = model_dir(name)
    info = get_model_info(name)
    if not is_downloaded(name):
        kwargs = {"repo_id": info["repo_id"], "local_dir": d}
        if info["kind"] == "gguf":
            kwargs["allow_patterns"] = ["*.gguf"]
        snapshot_download(**kwargs)
    if not is_downloaded(name):
        missing = (_bf16_missing_files(d) if info["kind"] == "bf16"
                   else [f for f in REQUIRED_GGUF_FILES if not (d / f).is_file()])
        raise RuntimeError(f"Incomplete WeMM download for {name}: missing {missing}")
    return d
