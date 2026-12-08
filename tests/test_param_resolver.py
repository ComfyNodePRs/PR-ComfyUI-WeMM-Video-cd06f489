import pytest

from param_resolver import (
    resolve_auto_params,
    kv_bytes_per_token,
    estimate_prompt_tokens,
)

GIB = 1024 ** 3
KV9 = 128 * 1024   # 9B: 2 * 32 layers * 4 kv heads * 256 head_dim * 2 bytes
KV2 = 64 * 1024    # 2B class


def base(**kw):
    d = dict(max_new_tokens=-1, fps=-1, max_frames=-1, total_pixels=-1,
             context_size=-1,
             model_bytes=20 * GIB, device_total_bytes=48 * GIB,
             kv_bytes_per_token=KV9, prompt_tokens=50)
    d.update(kw)
    return d


def test_passthrough_when_all_explicit():
    # Explicit values always win, even when they clearly do not fit.
    out = resolve_auto_params(max_new_tokens=4096, fps=5.0, max_frames=128,
                              total_pixels=1048576, context_size=8192,
                              model_bytes=40 * GIB,
                              device_total_bytes=8 * GIB,
                              kv_bytes_per_token=KV9)
    assert out == {"max_new_tokens": 4096, "fps": 5.0, "max_frames": 128,
                   "total_pixels": 1048576, "context_size": 8192}


def test_auto_defaults_when_headroom():
    out = resolve_auto_params(**base())
    assert out == {"max_new_tokens": 512, "fps": 1.0, "max_frames": 16,
                   "total_pixels": 262144, "context_size": 4096}


def test_auto_video_fits_on_big_card():
    out = resolve_auto_params(**base(video_frames=30))
    assert out == {"max_new_tokens": 512, "fps": 1.0, "max_frames": 16,
                   "total_pixels": 262144, "context_size": 4096}


def test_auto_video_shrinks_on_tiny_card():
    # 8 GiB card, ~5 GiB weights -> 1000 token budget.
    # Default video (16 frames) costs 2048 tokens by itself (per-pair token
    # floor 256 x 8 pairs); the resolver must shrink pixels to the floor,
    # then frames to 4 (512 tokens), then clamp max_new_tokens to fit.
    budget = 1000 * KV2
    out = resolve_auto_params(max_new_tokens=-1, fps=-1, max_frames=-1,
                              total_pixels=-1, context_size=-1,
                              model_bytes=8 * GIB - 3 * GIB - budget,
                              device_total_bytes=8 * GIB,
                              kv_bytes_per_token=KV2, prompt_tokens=100,
                              video_frames=16)
    assert out["max_frames"] == 4
    assert 32768 <= out["total_pixels"] <= 262144
    # 1000 - (512 + 100) - 8 = 380
    assert out["max_new_tokens"] == 380
    assert out["fps"] == 1.0


def test_weights_do_not_fit_raises():
    with pytest.raises(ValueError, match="fit"):
        resolve_auto_params(**base(model_bytes=6 * GIB,
                                   device_total_bytes=8 * GIB))


def test_max_new_tokens_clamped_to_budget():
    # Budget 4000 tokens, prompt 3500 -> 512 does not fit, clamp to 492.
    budget_bytes = 4000 * KV9
    out = resolve_auto_params(**base(model_bytes=48 * GIB - 3 * GIB - budget_bytes,
                                     prompt_tokens=3500))
    # 4000 - 3500 - 8 = 492
    assert out["max_new_tokens"] == 492


def test_no_room_for_generation_raises():
    budget_bytes = 3560 * KV9
    with pytest.raises(ValueError, match="[Gg]eneration|VRAM|memory"):
        resolve_auto_params(**base(prompt_tokens=3500,
                                   model_bytes=48 * GIB - 3 * GIB - budget_bytes))


def test_explicit_max_new_tokens_that_cannot_fit_raises():
    # Media auto-shrink runs to the floor, then the explicit 2000 still
    # cannot fit: fail with a clear error instead of an OOM mid-run.
    budget_bytes = 2500 * KV9
    with pytest.raises(ValueError):
        resolve_auto_params(max_new_tokens=2000, fps=-1, max_frames=-1,
                            total_pixels=-1, context_size=-1,
                            model_bytes=48 * GIB - 3 * GIB - budget_bytes,
                            device_total_bytes=48 * GIB,
                            kv_bytes_per_token=KV9, prompt_tokens=500,
                            video_frames=16)


def test_audio_token_estimate_clamped():
    # 10s audio on a big card: 250 tokens, still fits -> defaults.
    out = resolve_auto_params(**base(audio_seconds=10))
    assert out["max_new_tokens"] == 512
    # 200s audio clamps to 2048 tokens; on a 48G/20G card the budget is
    # ~217k tokens so it still fits.
    out2 = resolve_auto_params(**base(audio_seconds=200))
    assert out2["max_new_tokens"] == 512


def test_auto_context_grows_with_large_media():
    out = resolve_auto_params(**base(
        max_new_tokens=512,
        fps=1.0,
        max_frames=96,
        total_pixels=12_582_912,
        context_size=-1,
        video_frames=96,
    ))
    # 50 prompt + 48 temporal pairs * 256 tokens + 512 generation
    # + 512 context margin + 8 safety = 13370; align up to 128.
    assert out["context_size"] == 13440
    assert out["context_size"] > 8192


def test_context_auto_with_other_params_explicit():
    out = resolve_auto_params(
        max_new_tokens=256, fps=1.0, max_frames=4,
        total_pixels=32768, context_size=-1,
        model_bytes=0, device_total_bytes=0,
        kv_bytes_per_token=KV2, prompt_tokens=20,
    )
    assert out["context_size"] == 4096


def test_auto_context_floor_is_not_reduced_by_small_vram_budget():
    out = resolve_auto_params(
        max_new_tokens=64, fps=1.0, max_frames=4,
        total_pixels=32768, context_size=-1,
        model_bytes=0, device_total_bytes=1,
        kv_bytes_per_token=KV2, prompt_tokens=1,
    )
    assert out["context_size"] == 4096


def test_kv_bytes_from_config():
    assert kv_bytes_per_token({"num_hidden_layers": 32, "num_key_value_heads": 4,
                               "head_dim": 256}) == 131072
    # head_dim derived when absent: hidden_size / (heads / kv_heads)
    assert kv_bytes_per_token({"num_hidden_layers": 32, "num_attention_heads": 16,
                               "num_key_value_heads": 4, "hidden_size": 4096}) == 131072
    assert kv_bytes_per_token({}) == 131072  # documented fallback


def test_estimate_prompt_tokens():
    assert estimate_prompt_tokens("你好世界") == 4
    ascii_tok = estimate_prompt_tokens("hello world, this is a test")
    assert 6 <= ascii_tok <= 10  # ~1 token / 4 ascii chars
    assert estimate_prompt_tokens("") == 0
