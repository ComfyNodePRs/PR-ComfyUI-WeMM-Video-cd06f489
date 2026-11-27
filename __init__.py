import logging
try:
    from wemm_video_node import WEMMVideo
    NODE_CLASS_MAPPINGS = {"WEMMVideo": WEMMVideo}
    NODE_DISPLAY_NAME_MAPPINGS = {"WEMMVideo": "WeMM-Video Inference"}
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
except Exception as e:
    logging.warning(f"[ComfyUI-WeMM-Video] Failed to load node: {e}")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}
