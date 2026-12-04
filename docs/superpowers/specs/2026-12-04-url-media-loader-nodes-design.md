# URL Media Loader Nodes — Design

Date: 2026-12-04
Status: draft (small change)

## Intent / Why

The WeMM-Video plugin already has `WEMMVideo` (the inference node) with optional
`images` (IMAGE), `audio` (AUDIO) and `video` (VIDEO) inputs, but no convenient way
to feed those inputs from a remote URL inside the UI. Three small helper nodes
download and normalize media so a user can point the workflow at URLs directly,
without pre-staging files in ComfyUI's `input/` dir.

## Goals

- Three new nodes under the `WeMM-Video` category, each feeding the matching
  `WEMMVideo` input type.
- Reuse existing deps only: `requests` (already required), `av` (PyAV, already
  required), `PIL` (already required). No new dependencies.
- Consistent with existing code style: English errors, `media_utils` helpers.

## Non-goals

- No auth/headers, no proxy config UI (inherit env, like existing `resolve_media`).
- Not a general-purpose media toolbox; only what WEMM-Video needs.

## Nodes

### LoadImageByUrl
- INPUT: `urls` — STRING, multiline. One image URL per line; blank lines ignored.
- BEHAVIOR:
  - Download each URL with `requests.get(url, timeout=(10,120))`.
  - Open with PIL, `exif_transpose`, convert to RGB.
  - Resize every image to the **first image's** (H, W) (PIL bilinear).
  - Stack into a `[B, H, W, C]` float32 tensor in [0,1], batch order = line order.
- OUTPUT: `IMAGE` (single batched tensor).
- ERRORS: zero valid URLs, or a failed download (report which URL).

### LoadAudioByUrl
- INPUT: `url` — STRING, single.
- BEHAVIOR:
  - Download to a temp file, decode with PyAV to **mono float32 @ 16000 Hz**
    (matches the WeMM audio extractor expectation).
  - Wrap as `{"waveform": [1, C, T] float, "sample_rate": 16000}`.
- OUTPUT: `AUDIO`.
- ERRORS: failed download, no audio stream, empty audio.

### LoadVideoByUrl
- INPUT: `url` — STRING, single; `max_frames` — INT, default 0 (= keep all), min 0.
- BEHAVIOR:
  - Download video to a temp file, decode all frames with PyAV to RGB float [0,1].
  - `F` = source frame count, or `max_frames` if set (evenly sampled); `fps` =
    source fps (or `F/duration` when capped).
  - Single frames tensor `[F, H, W, C]` float32 [0,1].
- OUTPUTS (two):
  - `VIDEO` = `{"frames": <tensor>, "fps": <float>}` (consumed by
    `media_utils.save_video` → PyAV re-encode; no audio key ⇒ `use_video_audio` stays False).
  - `IMAGE` = the same frames tensor as an `[F, H, W, C]` batch.
- ERRORS: failed download, no video stream, zero frames.

## Constraints / flagged

- **Memory**: decoding a video to a full in-RAM tensor is O(F·H·W·3). E.g. the
  27.8s / 48fps / 1280x704 test clip ≈ 1334 frames ≈ ~4.8 GB. `max_frames` is the
  safety valve; default 0 (all) is faithful but can OOM on long/high-fps clips.
- The `VIDEO` dict path re-encodes to mp4 inside `save_video` (lossy, one extra
  pass) — same path the built-in `LoadVideo` dict form uses; acceptable here.
- Audio/video URL decode uses PyAV, so it does NOT depend on `torchcodec` (the
  current video-inference blocker). These loader nodes work even while the
  torchcodec/FFmpeg issue is being resolved.

## Approach (chosen)

Decode-once-into-a-shared-frames-tensor, reused for both the `VIDEO` dict and the
`IMAGE` batch (avoids decoding twice). Rejected: file-backed `VideoInput` object for
the VIDEO output — more faithful/lossless but requires constructing ComfyUI's
internal `VideoInput` type, is fragile across versions, and the frames are already
in RAM for the requested `IMAGE` output anyway.

## What's left to the builder

- Node class placement: new module(s) or added to `wemm_video_node.py`; register in
  `__init__.py` `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS`.
- Where the download helpers live (`media_utils.py` vs. a new module).
- Tests in `tests/` (download via a local `file://` or monkeypatched `requests`,
  using small generated media), following existing test style.
