import importlib.util
import pathlib
import sys
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_bootstrap():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(
        "ffmpeg_bootstrap", ROOT / "ffmpeg_bootstrap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_init():
    spec = importlib.util.spec_from_file_location("wemm_init2", ROOT / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_skips_when_not_linux():
    mod = _load_bootstrap()
    with mock.patch.object(mod.platform, "system", return_value="Darwin"):
        assert mod.ensure_system_ffmpeg() is False


def test_skips_when_avcodec_already_mapped():
    mod = _load_bootstrap()
    with mock.patch.object(mod, "_proc_maps_contains", return_value=True):
        assert mod.ensure_system_ffmpeg() is False


def test_skips_when_no_chain_found():
    mod = _load_bootstrap()
    with mock.patch.object(mod, "_find_chain", return_value=None):
        assert mod.ensure_system_ffmpeg() is False


def test_skips_when_marker_symbol_missing():
    mod = _load_bootstrap()
    with mock.patch.object(mod, "_find_chain", return_value="/fake"), \
         mock.patch.object(mod, "_exports_symbol", return_value=False):
        assert mod.ensure_system_ffmpeg() is False


def test_preloads_full_chain_in_dependency_order():
    mod = _load_bootstrap()
    calls = []

    def fake_cdll(path, mode=None):
        calls.append((path, mode))
        return mock.Mock()

    # _proc_maps_contains is not mocked: pytest imports the plugin
    # __init__.py (rootdir carries one) which may have already preloaded
    # the real chain into this process, so force the check to "not mapped".
    with mock.patch.object(mod, "_proc_maps_contains", return_value=False), \
         mock.patch.object(mod, "_find_chain", return_value="/fake"), \
         mock.patch.object(mod, "_exports_symbol", return_value=True), \
         mock.patch.object(mod.ctypes, "CDLL", side_effect=fake_cdll):
        assert mod.ensure_system_ffmpeg() is True
    stems = [p.rsplit("/", 1)[-1] for p, _ in calls]
    assert stems == list(mod._CHAIN)
    assert all(m == mod.ctypes.RTLD_GLOBAL for _, m in calls)


def test_never_raises_when_cdll_fails():
    mod = _load_bootstrap()
    with mock.patch.object(mod, "_proc_maps_contains", return_value=False), \
         mock.patch.object(mod, "_find_chain", return_value="/fake"), \
         mock.patch.object(mod, "_exports_symbol", return_value=True), \
         mock.patch.object(mod.ctypes, "CDLL", side_effect=OSError("boom")):
        assert mod.ensure_system_ffmpeg() is False


def test_marker_symbol_is_what_core6_needs():
    mod = _load_bootstrap()
    # The distinguishing symbol that stock FFmpeg 6.x lacks; core6.so
    # must reference it or the bootstrap is solving the wrong problem.
    import subprocess
    und = subprocess.run(
        ["nm", "-D", "--undefined-only",
         "/app/comfyui/.venv/lib/python3.13/site-packages/torchcodec/libtorchcodec_core6.so"],
        capture_output=True, text=True,
    ).stdout
    assert mod._MARKER in und


def test_init_calls_bootstrap_before_registry():
    calls = []
    fake = mock.MagicMock()
    fake.ensure_system_ffmpeg.side_effect = lambda: calls.append(1) or True
    with mock.patch.dict(sys.modules, {"ffmpeg_bootstrap": fake}):
        mod = _load_init()
    assert calls == [1]
    assert "WEMMVideo" in mod.NODE_CLASS_MAPPINGS
