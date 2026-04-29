"""Audio normalization helpers used before SemantiCodec inference."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .constants import TARGET_SAMPLE_RATE


@dataclass(frozen=True)
class PreparedAudio:
    """Temporary normalized WAV file passed to the codec backend."""

    path: Path
    sample_rate: int
    duration_sec: float


def _to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples.astype(np.float32, copy=False)
    if samples.ndim == 2:
        return samples.mean(axis=1, dtype=np.float32)
    raise ValueError(f"Unsupported audio shape {samples.shape!r}.")


def _resample(samples: np.ndarray, sample_rate: int, target_sample_rate: int) -> np.ndarray:
    if sample_rate == target_sample_rate:
        return samples.astype(np.float32, copy=False)
    return resample_poly(samples, target_sample_rate, sample_rate).astype(np.float32)


def _prepare_waveform_array(
    path: str | Path,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    samples, sample_rate = sf.read(str(Path(path).expanduser().resolve()), always_2d=False)
    mono = _to_mono(np.asarray(samples))
    return _resample(mono, int(sample_rate), target_sample_rate)


def waveform_error_metrics(
    reference_path: str | Path,
    candidate_path: str | Path,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> dict[str, float]:
    """Compute simple aligned waveform error metrics for quick codec comparisons."""

    reference = _prepare_waveform_array(reference_path, target_sample_rate=target_sample_rate)
    candidate = _prepare_waveform_array(candidate_path, target_sample_rate=target_sample_rate)
    sample_count = min(reference.shape[0], candidate.shape[0])
    if sample_count <= 0:
        raise ValueError("Reference and candidate audio must both contain samples.")

    reference = reference[:sample_count]
    candidate = candidate[:sample_count]
    error = reference - candidate

    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    noise_power = float(np.mean(np.square(error)))
    signal_power = float(np.mean(np.square(reference)))
    if noise_power == 0.0:
        snr_db = float("inf")
    elif signal_power == 0.0:
        snr_db = float("-inf")
    else:
        snr_db = float(10.0 * np.log10(signal_power / noise_power))

    return {
        "aligned_sample_count": int(sample_count),
        "mae": mae,
        "rmse": rmse,
        "snr_db": snr_db,
    }


@contextmanager
def normalized_audio_file(
    input_path: str | Path,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
):
    """Convert any readable WAV-like input into a mono 16 kHz temp file."""

    input_path = Path(input_path).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input audio {input_path} does not exist.")

    samples, sample_rate = sf.read(str(input_path), always_2d=False)
    mono = _to_mono(np.asarray(samples))
    normalized = _resample(mono, int(sample_rate), target_sample_rate)
    duration_sec = float(normalized.shape[0] / target_sample_rate)

    tmp = NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    sf.write(str(tmp_path), normalized, target_sample_rate)

    try:
        yield PreparedAudio(
            path=tmp_path,
            sample_rate=target_sample_rate,
            duration_sec=duration_sec,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
