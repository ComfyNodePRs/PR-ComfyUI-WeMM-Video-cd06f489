"""Model registry, path resolution, and auto-download for WeMM-Video models."""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS: dict[str, dict] = {
    "WeMM-Video-2B": {"repo_id": "tencent/WeMM-Video-2B", "kind": "bf16"},
    "WeMM-Video-4B": {"repo_id": "tencent/WeMM-Video-4B", "kind": "bf16"},
    "WeMM-Video-9B": {"repo_id": "tencent/WeMM-Video-9B", "kind": "bf16"},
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


def is_downloaded(name: str) -> bool:
    d = model_dir(name)
    if get_kind(name) == "bf16":
        return (d / "config.json").is_file()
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
        if info["kind"] == "bf16":
            missing = ["config.json"] if not (d / "config.json").is_file() else []
        else:
            missing = [f for f in REQUIRED_GGUF_FILES if not (d / f).is_file()]
        raise RuntimeError(f"Incomplete WeMM download: missing {missing}")
    return d
