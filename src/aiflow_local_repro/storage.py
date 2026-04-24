"""Serialization helpers for token bundles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REQUIRED_KEYS = {
    "tokens",
    "token_rate",
    "semantic_vocab_size",
    "sample_rate",
    "duration_sec",
    "codec_bitrate_kbps",
}


def normalize_tokens_array(tokens: np.ndarray) -> np.ndarray:
    """Normalize tokens into the `[1, frames, channels]` layout."""

    array = np.asarray(tokens)
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    if array.ndim != 3:
        raise ValueError(
            "SemantiCodec tokens must be a 2D or 3D array, "
            f"received shape {array.shape!r}."
        )
    return array.astype(np.int32, copy=False)


def estimate_codec_bitrate_kbps(
    tokens: np.ndarray,
    duration_sec: float,
    semantic_vocab_size: int,
) -> float:
    if duration_sec <= 0:
        return 0.0
    bits_per_symbol = max(1, math.ceil(math.log2(max(2, semantic_vocab_size))))
    return float(tokens.size * bits_per_symbol / duration_sec / 1000.0)


@dataclass(frozen=True)
class TokenBundle:
    tokens: np.ndarray
    token_rate: int
    semantic_vocab_size: int
    sample_rate: int
    duration_sec: float
    codec_bitrate_kbps: float

    @property
    def token_count(self) -> int:
        return int(self.tokens.size)

    @property
    def frame_count(self) -> int:
        return int(self.tokens.shape[1])


def save_token_bundle(bundle: TokenBundle, output_path: str | Path) -> int:
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        tokens=normalize_tokens_array(bundle.tokens),
        token_rate=np.int32(bundle.token_rate),
        semantic_vocab_size=np.int32(bundle.semantic_vocab_size),
        sample_rate=np.int32(bundle.sample_rate),
        duration_sec=np.float64(bundle.duration_sec),
        codec_bitrate_kbps=np.float64(bundle.codec_bitrate_kbps),
    )
    return output_path.stat().st_size


def load_token_bundle(input_path: str | Path) -> TokenBundle:
    input_path = Path(input_path).expanduser().resolve()
    with np.load(input_path, allow_pickle=False) as payload:
        missing = REQUIRED_KEYS.difference(payload.files)
        if missing:
            raise ValueError(
                f"Token file {input_path} is missing required keys: {sorted(missing)}."
            )
        tokens = normalize_tokens_array(payload["tokens"])
        return TokenBundle(
            tokens=tokens,
            token_rate=int(payload["token_rate"].item()),
            semantic_vocab_size=int(payload["semantic_vocab_size"].item()),
            sample_rate=int(payload["sample_rate"].item()),
            duration_sec=float(payload["duration_sec"].item()),
            codec_bitrate_kbps=float(payload["codec_bitrate_kbps"].item()),
        )
