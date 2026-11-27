import importlib.util, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

def _load_init():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("wemm_init", ROOT / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_init_exposes_mappings():
    mod = _load_init()
    assert mod.NODE_CLASS_MAPPINGS["WEMMVideo"].FUNCTION == "run"
    assert mod.NODE_DISPLAY_NAME_MAPPINGS["WEMMVideo"] == "WeMM-Video Inference"

def test_node_class_is_wemmvideo():
    mod = _load_init()
    from wemm_video_node import WEMMVideo
    assert mod.NODE_CLASS_MAPPINGS["WEMMVideo"] is WEMMVideo
