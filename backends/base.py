from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol


@dataclass
class InferenceRequest:
    model_name: str
    model_path: Path
    user_prompt: str
    system_prompt: str = ""
    image_paths: List[Path] = field(default_factory=list)
    audio_path: Optional[Path] = None
    video_path: Optional[Path] = None
    use_video_audio: bool = False
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    enable_thinking: bool = False
    fps: float = 1.0
    max_frames: int = 16
    total_pixels: int = 262144
    gpu_layers: int = 0
    context_size: int = 8192
    threads: int = 4


class Backend(Protocol):
    def infer(self, req: InferenceRequest) -> str: ...
