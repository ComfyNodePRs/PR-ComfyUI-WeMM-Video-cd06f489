import torch
import numpy as np
from pathlib import Path
import media_utils as mu

def test_save_images_writes_one_png_per_frame(tmp_path):
    imgs = torch.rand(3, 8, 8, 3)
    paths = mu.save_images(imgs, tmp_path)
    assert len(paths) == 3 and all(p.suffix == ".png" and p.is_file() for p in paths)
    from PIL import Image
    arr = np.array(Image.open(paths[0]))
    assert arr.shape == (8, 8, 3)
    # value round-trip (PNG is lossless 8-bit)
    assert abs(arr[0,0,0].item() - round(imgs[0,0,0,0].item()*255)) <= 1

def test_save_images_empty_batch(tmp_path):
    assert mu.save_images(torch.zeros(0, 4, 4, 3), tmp_path) == []

def test_save_audio_writes_wav(tmp_path):
    sr = 16000
    wav = torch.zeros(1, 1, sr)  # 1s silence
    p = mu.save_audio({"waveform": wav, "sample_rate": sr}, tmp_path)
    import soundfile as sf
    data, rate = sf.read(p)
    assert rate == sr and data.shape[0] == sr

def test_has_video_audio_frames_only_dict():
    v = {"frames": torch.zeros(2, 4, 4, 3), "fps": 1.0}
    assert mu.has_video_audio(v) is False

def test_clean_dir_removes_tree(tmp_path):
    sub = tmp_path / "x"; sub.mkdir(); (sub / "f").write_text("z")
    mu.clean_dir(sub)
    assert not sub.exists()
