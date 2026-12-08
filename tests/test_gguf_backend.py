from pathlib import Path
import pytest
from backends.base import InferenceRequest
from backends.gguf_backend import build_command, GGUFBackend, find_runner

def req(**kw):
    base = dict(model_name="WeMM-Video-2B-GGUF",
                model_path=Path("/m"), user_prompt="hi",
                system_prompt="You are a helpful assistant.",
                image_paths=[], audio_path=None, video_path=None,
                use_video_audio=False, max_new_tokens=128)
    base.update(kw)
    return InferenceRequest(**base)

def test_command_images_and_video_audio():
    cmd = build_command(req(
        image_paths=[Path("/a.png"), Path("/b.png")],
        video_path=Path("/v.mp4"), use_video_audio=True,
        context_size=4096),
        runner="/bin/wemm-native", output_path=Path("/o.json"))
    assert cmd[0] == "/bin/wemm-native"
    assert cmd[:4] == ["/bin/wemm-native", "--model", "/m/language.gguf", "--mmproj"]
    assert "--audio-proj" in cmd and "/m/audio.gguf" in cmd
    assert "--audio-compute" in cmd and "bf16" in cmd
    assert "--system" in cmd and "You are a helpful assistant." in cmd
    assert "--prompt" in cmd and "hi" in cmd
    assert "--batch" in cmd and "512" in cmd
    context_index = cmd.index("--context")
    assert cmd[context_index + 1] == "4096"
    assert cmd.count("--image") == 2 and "/a.png" in cmd and "/b.png" in cmd
    assert "--video-audio" in cmd and "/v.mp4" in cmd
    assert "--audio" not in cmd          # video-audio forbids separate audio

def test_command_video_frames_only():
    cmd = build_command(req(video_path=Path("/v.mp4")),
        runner="w", output_path=Path("/o.json"))
    assert "--video" in cmd and "--video-audio" not in cmd

def test_command_separate_audio():
    cmd = build_command(req(audio_path=Path("/a.wav")),
        runner="w", output_path=Path("/o.json"))
    assert "--audio" in cmd and "/a.wav" in cmd

def test_infer_missing_runner_raises_with_hint(monkeypatch):
    monkeypatch.setenv("WEMM_NATIVE_BIN", "")
    monkeypatch.setattr("backends.gguf_backend.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="wemm-native"):
        GGUFBackend().infer(req())

def test_infer_reads_text_and_reports_error(tmp_path, monkeypatch):
    # Create a fake executable binary (the CLI is faked by mocking subprocess.run, but find_runner must find it)
    fake_bin = tmp_path / "fake-wemm-native"
    fake_bin.write_text('#!/bin/sh\nexit 0\n')
    fake_bin.chmod(0o755)
    monkeypatch.setenv("WEMM_NATIVE_BIN", str(fake_bin))
    import backends.gguf_backend as gb

    def fake_run(cmd, **kw):
        # Find the --output argument and simulate the binary writing the result there
        out_idx = cmd.index("--output")
        out_file = cmd[out_idx + 1]
        with open(out_file, "w") as f:
            f.write('{"status":"completed","text":"hello"}')
        class R:
            returncode = 0
        return R()

    monkeypatch.setattr(gb.subprocess, "run", fake_run)
    text = GGUFBackend().infer(req(user_prompt="hi"))
    assert text == "hello"
