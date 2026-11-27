import shutil

import numpy as np
import torch
from pathlib import Path


def save_images(images: torch.Tensor, out_dir: Path) -> list:
    """Save a [B,H,W,C] float tensor in [0,1] as PNG files into out_dir.

    Returns the list of written paths, in batch order. Empty list if B==0.
    """
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if images.numel() == 0:
        return []
    paths = []
    for i in range(images.shape[0]):
        arr = np.round(images[i].detach().cpu().numpy().clip(0.0, 1.0) * 255).astype(np.uint8)
        p = out_dir / f"img_{i}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


def save_audio(audio: dict, out_dir: Path) -> Path:
    """Save an audio dict {"waveform": [B,C,T] float, "sample_rate": int} as 16-bit PCM audio.wav.

    Squeezes the batch dim. Returns the path of the written file.
    """
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wf = audio["waveform"][0]  # squeeze batch dim -> [C, T]
    wf = wf.detach().cpu().numpy().astype(np.float32)
    if wf.ndim == 2:
        wf = wf.T  # soundfile expects [T, C]
    p = out_dir / "audio.wav"
    sf.write(p, wf, audio["sample_rate"], subtype="PCM_16")
    return p


def save_video(video, out_dir: Path) -> Path:
    """Save a video into out_dir as video.mp4 and return the path.

    If the input exposes a callable save_to (ComfyUI VideoInput), use it.
    Otherwise, expect a dict with "frames" [F,H,W,C] float [0,1] and "fps",
    and encode with PyAV (H.264, yuv420p).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "video.mp4"
    save_to = getattr(video, "save_to", None)
    if callable(save_to):
        video.save_to(str(p))
        return p
    import av

    frames = video["frames"]
    fps = float(video["fps"])
    if isinstance(frames, torch.Tensor):
        frames = frames.detach().cpu().numpy()
    frames = np.clip(frames, 0.0, 1.0).astype(np.float32)

    container = av.open(str(p), mode="w")
    stream = container.add_stream("h264", rate=fps)
    stream.pix_fmt = "yuv420p"
    for frame in frames:
        vframe = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
        for packet in stream.encode(vframe):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()
    return p


def has_video_audio(video) -> bool:
    """True if the video carries an audio stream.

    VideoInput form: get_components().audio is not None.
    Dict form: video.get("audio") is not None.
    """
    if isinstance(video, dict):
        return video.get("audio") is not None
    components = getattr(video, "get_components", None)
    if callable(components):
        return components().audio is not None
    return False


def clean_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
