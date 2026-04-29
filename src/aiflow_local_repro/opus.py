"""FFmpeg-backed Opus baseline for codec comparisons."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import soundfile as sf

from .constants import TARGET_SAMPLE_RATE


def ensure_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg is required for the Opus baseline but was not found in PATH.")
    return ffmpeg_path


def _run_ffmpeg(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"ffmpeg failed: {stderr}")


def opus_round_trip(
    *,
    input_wav: str | Path,
    output_dir: str | Path,
    bitrate_kbps: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[Path, Path, float, float, float]:
    """Encode to Opus and decode back to PCM WAV."""

    ffmpeg = ensure_ffmpeg()
    input_wav = Path(input_wav).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    opus_path = output_dir / "opus.opus"
    decoded_wav_path = output_dir / "opus.wav"

    encode_start = time.perf_counter()
    _run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-i",
            str(input_wav),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-b:a",
            f"{bitrate_kbps}k",
            "-vbr",
            "off",
            str(opus_path),
        ]
    )
    encode_time_sec = time.perf_counter() - encode_start

    decode_start = time.perf_counter()
    _run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-i",
            str(opus_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(decoded_wav_path),
        ]
    )
    decode_time_sec = time.perf_counter() - decode_start

    samples, decoded_sample_rate = sf.read(str(decoded_wav_path), always_2d=False)
    output_duration_sec = float(len(samples) / decoded_sample_rate)

    return opus_path, decoded_wav_path, encode_time_sec, decode_time_sec, output_duration_sec
