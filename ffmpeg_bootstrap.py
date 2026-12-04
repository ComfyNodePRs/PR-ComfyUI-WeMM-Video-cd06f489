"""Preload the system FFmpeg 6 shared libraries before torchcodec loads.

Why this exists
---------------
The ComfyUI venv's python is a symlink to the miniconda python binary,
whose RPATH ($ORIGIN/../lib) points at the conda prefix. When
torchcodec's libtorchcodec_core6.so is dlopen'd, its DT_NEEDED
"libavcodec.so.60" is therefore resolved through that RPATH and lands on
the conda FFmpeg (6.0.1), which lacks symbols such as
``av_packet_side_data_get`` that the wheel's core6 build requires. The
result is::

    OSError: libtorchcodec_core6.so: undefined symbol:
             av_packet_side_data_get, version LIBAVCODEC_60

This box's system FFmpeg (6.1.1 in /usr/lib/x86_64-linux-gnu) is a build
that carries those symbols under the 6.x sonames, so it satisfies the
wheel completely. LD_LIBRARY_PATH cannot fix this (the executable's
DT_RPATH is searched before LD_LIBRARY_PATH), so instead we preload the
system chain with RTLD_GLOBAL *before* torchcodec is imported: once a
library with soname ``libavcodec.so.60`` is loaded, the loader reuses that
instance for the core library's DT_NEEDED entry, whatever the RPATH says.

Best-effort by design: anything unexpected is logged and swallowed so a
host without this exact FFmpeg build still gets the normal torchcodec
error message.
"""

import ctypes
import logging
import os
import platform
import re
import subprocess

log = logging.getLogger("wemm.ffmpeg_bootstrap")

# FFmpeg 6.x sonames, in dependency order (dependencies first).
_CHAIN = (
    "libavutil.so.58",
    "libswresample.so.4",
    "libswscale.so.7",
    "libavcodec.so.60",
    "libavformat.so.60",
    "libavfilter.so.9",
)

# A symbol the wheel's core6 build needs that stock FFmpeg 6.x does not
# export. Used to confirm the candidate chain is the right build before
# committing to the preload.
_MARKER = "av_packet_side_data_get"

_CANDIDATE_DIRS = (
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib",
    "/usr/local/lib",
    "/lib/x86_64-linux-gnu",
    "/lib",
)


def _proc_maps_contains(fragment):
    """True if a mapped file in this process contains *fragment* in its path."""
    try:
        with open("/proc/self/maps") as f:
            return any(fragment in line for line in f)
    except OSError:
        return False


def _find_chain():
    """First candidate dir that holds the whole FFmpeg 6.x chain, else None."""
    for d in _CANDIDATE_DIRS:
        if all(os.path.exists(os.path.join(d, stem)) for stem in _CHAIN):
            return d
    return None


def _exports_symbol(path, symbol):
    """True if the shared object exports *symbol* (dynamic symbols only)."""
    try:
        out = subprocess.run(
            ["nm", "-D", path], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "T" and parts[2].split("@")[0] == symbol:
            return True
    return False


def ensure_system_ffmpeg():
    """Preload the system FFmpeg 6 chain so torchcodec can dlopen core6.

    Returns True if the preload happened, False if it was skipped or
    failed. Never raises.
    """
    try:
        if platform.system() != "Linux":
            return False
        if _proc_maps_contains("libavcodec.so.60"):
            log.debug("libavcodec.so.60 already mapped; skipping bootstrap")
            return False
        chain_dir = _find_chain()
        if chain_dir is None:
            log.debug("no system FFmpeg 6.x chain found; skipping bootstrap")
            return False
        avcodec = os.path.join(chain_dir, "libavcodec.so.60")
        if not _exports_symbol(avcodec, _MARKER):
            log.debug(
                "system libavcodec lacks %s; not preloading", _MARKER
            )
            return False
        for stem in _CHAIN:
            path = os.path.join(chain_dir, stem)
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        log.info("preloaded system FFmpeg chain from %s", chain_dir)
        return True
    except Exception as e:  # noqa: BLE001 - bootstrap must never break startup
        log.warning("ffmpeg bootstrap failed (continuing without it): %s", e)
        return False
