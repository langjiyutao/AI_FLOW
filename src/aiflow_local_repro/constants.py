"""Shared defaults for the local reproduction CLI."""

from __future__ import annotations

import os
from pathlib import Path

TARGET_SAMPLE_RATE = 16_000
PCM_SAMPLE_WIDTH_BYTES = 2
PACKET_DURATION_MS = 100
DEFAULT_TOKEN_RATE = 100
DEFAULT_SEMANTIC_VOCAB_SIZE = 4096
DEFAULT_DEVICE = "auto"
DEFAULT_CHANNEL_KBPS = 2.0
DEFAULT_LATENCY_MS = 200
DEFAULT_CACHE_DIR = Path(
    os.environ.get(
        "AIFLOW_REPRO_CACHE_DIR",
        Path.home() / ".cache" / "aiflow-local-repro" / "semanticodec",
    )
)
