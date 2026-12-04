import importlib.util, sys, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent

def _load_init():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("wemm_init", ROOT / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_init_loads_without_sys_path_help():
    # Mimic this ComfyUI version's load_custom_node: it execs __init__.py
    # by file location WITHOUT adding the node dir to sys.path. The node
    # must self-bootstrap or the registry stays empty.
    script = (
        "import importlib.util, sys\n"
        f"assert {str(ROOT)!r} not in sys.path\n"
        f"spec = importlib.util.spec_from_file_location('wemm_init', {str(ROOT / '__init__.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        'assert mod.NODE_CLASS_MAPPINGS.get("WEMMVideo"), '
        '"WEMMVideo did not register without sys.path help"\n'
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, cwd=str(ROOT.parent),
    )
    assert result.returncode == 0, result.stderr

def test_init_exposes_mappings():
    mod = _load_init()
    assert mod.NODE_CLASS_MAPPINGS["WEMMVideo"].FUNCTION == "run"
    assert mod.NODE_DISPLAY_NAME_MAPPINGS["WEMMVideo"] == "WeMM-Video Inference"

def test_node_class_is_wemmvideo():
    mod = _load_init()
    from wemm_video_node import WEMMVideo
    assert mod.NODE_CLASS_MAPPINGS["WEMMVideo"] is WEMMVideo
