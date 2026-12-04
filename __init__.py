import logging
import os
import sys

# Some ComfyUI loaders exec __init__.py by file location without adding the
# node dir to sys.path, which breaks the top-level imports below. Bootstrap
# our own directory so sibling modules resolve in every case.
_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _NODE_DIR not in sys.path:
    sys.path.insert(0, _NODE_DIR)

try:
    from wemm_video_node import WEMMVideo
    NODE_CLASS_MAPPINGS = {"WEMMVideo": WEMMVideo}
    NODE_DISPLAY_NAME_MAPPINGS = {"WEMMVideo": "WeMM-Video Inference"}
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
except Exception as e:
    logging.warning(f"[ComfyUI-WeMM-Video] Failed to load node: {e}")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}
