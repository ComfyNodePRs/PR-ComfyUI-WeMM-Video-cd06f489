import logging
import os
import sys

# Some ComfyUI loaders exec __init__.py by file location without adding the
# node dir to sys.path, which breaks the top-level imports below. Bootstrap
# our own directory so sibling modules resolve in every case.
_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _NODE_DIR not in sys.path:
    sys.path.insert(0, _NODE_DIR)

# Preload the system FFmpeg 6 chain (RTLD_GLOBAL) so torchcodec's
# libtorchcodec_core6.so resolves libavcodec.so.60 to the system build
# (which has av_packet_side_data_get) instead of the miniconda 6.0.1
# that the venv python's RPATH would pick. Must run before any
# torchcodec import. Best-effort; never raises.
try:
    import ffmpeg_bootstrap
    ffmpeg_bootstrap.ensure_system_ffmpeg()
except Exception as e:
    logging.warning(f"[ComfyUI-WeMM-Video] ffmpeg bootstrap failed: {e}")

try:
    from wemm_video_node import WEMMVideo
    NODE_CLASS_MAPPINGS = {"WEMMVideo": WEMMVideo}
    NODE_DISPLAY_NAME_MAPPINGS = {"WEMMVideo": "WeMM-Video Inference"}
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
except Exception as e:
    logging.warning(f"[ComfyUI-WeMM-Video] Failed to load node: {e}")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}
