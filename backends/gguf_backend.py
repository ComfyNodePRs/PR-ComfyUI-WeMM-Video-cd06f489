import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

from backends.base import Backend, InferenceRequest


def find_runner() -> Optional[str]:
    which = shutil.which("wemm-native")
    if which:
        return which
    env = os.environ.get("WEMM_NATIVE_BIN")
    if env and os.path.isfile(env):
        return env
    return None


def build_command(req: InferenceRequest, runner: str, output_path: Path) -> List[str]:
    cmd: List[str] = [
        runner,
        "--model", str(req.model_path / "language.gguf"),
        "--mmproj", str(req.model_path / "mmproj.gguf"),
        "--audio-proj", str(req.model_path / "audio.gguf"),
        "--audio-compute", "bf16",
        "--system", req.system_prompt,
        "--prompt", req.user_prompt,
        "--output", str(output_path),
        "--gpu-layers", str(req.gpu_layers),
        "--context", str(req.context_size),
        "--batch", "512",
        "--threads", str(req.threads),
        "--fps", str(req.fps),
        "--max-frames", str(req.max_frames),
        "--total-pixels", str(req.total_pixels),
        "--max-new-tokens", str(req.max_new_tokens),
    ]
    for p in req.image_paths:
        cmd += ["--image", str(p)]
    if req.video_path is not None:
        if req.use_video_audio:
            cmd += ["--video-audio", str(req.video_path)]
        else:
            cmd += ["--video", str(req.video_path)]
    if req.audio_path is not None and not req.use_video_audio:
        cmd += ["--audio", str(req.audio_path)]
    return cmd


class GGUFBackend(Backend):
    def infer(self, req: InferenceRequest) -> str:
        runner = find_runner()
        if not runner:
            raise RuntimeError(
                "wemm-native not found. Build it from the Tencent/WeMM-Video repo "
                "(native/build.py) and put its bin dir on PATH, or set WEMM_NATIVE_BIN."
            )
        tmpdir = tempfile.mkdtemp()
        output_path = Path(tmpdir) / "result.json"
        try:
            cmd = build_command(req, runner, output_path)
            try:
                result = subprocess.run(cmd, timeout=600, capture_output=True, text=True)
            except subprocess.TimeoutExpired:
                raise RuntimeError("GGUF inference timed out")
            if result.returncode != 0:
                message = None
                try:
                    message = json.loads(result.stdout).get("error")
                except (ValueError, AttributeError, TypeError):
                    message = None
                if not message:
                    message = f"gguf inference failed (exit {result.returncode}): {result.stderr.strip()[-2000:]}"
                raise RuntimeError(message)
            with open(output_path) as f:
                data = json.load(f)
            return data["text"]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
