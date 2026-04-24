"""Thin wrapper around the external SemantiCodec package."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest import mock
import warnings

import numpy as np

from .constants import DEFAULT_CACHE_DIR
from .storage import normalize_tokens_array


@dataclass(frozen=True)
class CodecConfig:
    token_rate: int
    semantic_vocab_size: int
    device: str = "auto"
    cache_dir: Path = DEFAULT_CACHE_DIR


class SemantiCodecAdapter:
    """Lazy-loading adapter with explicit CPU fallback for flaky MPS runs."""

    def __init__(self, config: CodecConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._backend = None
        self.active_device: str | None = None

    def _load_backend_class(self):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Importing from timm\.models\.layers is deprecated, please import via timm\.layers",
                category=FutureWarning,
            )
            from semanticodec import SemantiCodec

        return SemantiCodec

    @contextmanager
    def _patch_torchaudio_load(self):
        import soundfile as sf
        import torch
        import torchaudio

        def _soundfile_load(filepath, frame_offset: int = 0, num_frames: int = -1, *args, **kwargs):
            frames = -1 if num_frames in (-1, None) else int(num_frames)
            audio, sample_rate = sf.read(
                str(filepath),
                start=int(frame_offset),
                frames=frames,
                always_2d=True,
                dtype="float32",
            )
            waveform = torch.from_numpy(np.ascontiguousarray(audio.T))
            return waveform, int(sample_rate)

        with mock.patch.object(torchaudio, "load", side_effect=_soundfile_load):
            yield

    def _available_devices(self) -> set[str]:
        import torch

        available = {"cpu"}
        if torch.cuda.is_available():
            available.add("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            available.add("mps")
        return available

    def _candidate_devices(self) -> list[str]:
        available = self._available_devices()
        requested = self.config.device

        if requested == "auto":
            order = [device for device in ("cuda", "mps", "cpu") if device in available]
            return order or ["cpu"]

        if requested == "cpu":
            return ["cpu"]

        if requested in ("cuda", "mps"):
            if requested in available:
                return [requested, "cpu"]
            return ["cpu"]

        raise ValueError(f"Unsupported device {requested!r}.")

    @contextmanager
    def _force_backend_device(self, target_device: str):
        import torch

        with ExitStack() as stack:
            if target_device == "cpu":
                stack.enter_context(mock.patch("torch.cuda.is_available", return_value=False))
                if hasattr(torch.backends, "mps"):
                    stack.enter_context(
                        mock.patch("torch.backends.mps.is_available", return_value=False)
                    )
            elif target_device == "mps":
                stack.enter_context(mock.patch("torch.cuda.is_available", return_value=False))
            elif target_device == "cuda" and hasattr(torch.backends, "mps"):
                stack.enter_context(
                    mock.patch("torch.backends.mps.is_available", return_value=False)
                )
            yield

    def _ensure_backend(self):
        if self._backend is not None:
            return self._backend

        errors: list[str] = []
        backend_cls = self._load_backend_class()

        for candidate in self._candidate_devices():
            try:
                with self._force_backend_device(candidate), warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"`torch\.nn\.utils\.weight_norm` is deprecated in favor of `torch\.nn\.utils\.parametrizations\.weight_norm`\.",
                        category=FutureWarning,
                    )
                    backend = backend_cls(
                        token_rate=self.config.token_rate,
                        semantic_vocab_size=self.config.semantic_vocab_size,
                        cache_path=str(self.cache_dir),
                    )
                self._sync_non_buffer_tensors(backend)
                self._backend = backend
                self.active_device = candidate
                return backend
            except Exception as exc:  # pragma: no cover - exercised through CPU fallback path
                errors.append(f"{candidate}: {type(exc).__name__}: {exc}")

        if any("socksio" in message.lower() for message in errors):
            raise RuntimeError(
                "Failed to initialize SemantiCodec backend because the current environment "
                "is using a SOCKS proxy but the optional dependency `socksio` is missing. "
                "Run `uv sync --group dev` (or `uv add socksio`) and try again. "
                f"Original errors: {'; '.join(errors)}"
            )
        if any("no module named 'requests'" in message.lower() for message in errors):
            raise RuntimeError(
                "Failed to initialize SemantiCodec backend because the upstream package needs "
                "the `requests` dependency at runtime. Run `uv sync --group dev` and try again. "
                f"Original errors: {'; '.join(errors)}"
            )

        joined = "; ".join(errors) if errors else "unknown initialization error"
        raise RuntimeError(f"Failed to initialize SemantiCodec backend: {joined}")

    def _sync_non_buffer_tensors(self, backend) -> None:
        """Move upstream plain tensor attributes that `Module.to()` misses."""

        backend_device = getattr(backend, "device", None)
        if backend_device is None:
            return

        encoder = getattr(backend, "encoder", None)
        centroid = getattr(encoder, "centroid_npy", None)
        if centroid is not None and getattr(centroid, "device", None) != backend_device:
            encoder.centroid_npy = centroid.to(backend_device)

    def encode_prepared_file(self, prepared_wav_path: str | Path) -> np.ndarray:
        backend = self._ensure_backend()
        self._sync_non_buffer_tensors(backend)
        with self._patch_torchaudio_load():
            tokens = backend.encode(str(prepared_wav_path))
        if hasattr(tokens, "detach"):
            tokens = tokens.detach().cpu().numpy()
        return normalize_tokens_array(tokens)

    def decode_tokens(self, tokens: np.ndarray) -> np.ndarray:
        import torch

        backend = self._ensure_backend()
        self._sync_non_buffer_tensors(backend)
        tensor = torch.from_numpy(normalize_tokens_array(tokens).astype(np.int64, copy=False))
        backend_device = getattr(backend, "device", None)
        if backend_device is not None:
            tensor = tensor.to(backend_device)

        waveform = backend.decode(tensor)
        if hasattr(waveform, "detach"):
            waveform = waveform.detach().cpu().numpy()
        return np.asarray(waveform, dtype=np.float32)
