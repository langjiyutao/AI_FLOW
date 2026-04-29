"""Metrics exported by the demo command."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .constants import PCM_SAMPLE_WIDTH_BYTES, TARGET_SAMPLE_RATE


@dataclass(frozen=True)
class DemoMetrics:
    input_duration_sec: float
    output_duration_sec: float
    token_count: int
    serialized_size_bytes: int
    codec_bitrate_kbps: float
    effective_bitrate_kbps: float
    compression_ratio_vs_pcm16: float
    encode_time_sec: float
    decode_time_sec: float
    theoretical_transfer_time_sec: float
    channel_kbps: float
    latency_ms: int
    packet_count: int
    packet_duration_ms: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def build_demo_metrics(
    *,
    input_duration_sec: float,
    output_duration_sec: float,
    token_count: int,
    serialized_size_bytes: int,
    codec_bitrate_kbps: float,
    encode_time_sec: float,
    decode_time_sec: float,
    theoretical_transfer_time_sec: float,
    channel_kbps: float,
    latency_ms: int,
    packet_count: int,
    packet_duration_ms: int,
) -> DemoMetrics:
    effective_bitrate_kbps = 0.0
    if input_duration_sec > 0:
        effective_bitrate_kbps = serialized_size_bytes * 8 / input_duration_sec / 1000.0

    raw_pcm16_bytes = int(input_duration_sec * TARGET_SAMPLE_RATE * PCM_SAMPLE_WIDTH_BYTES)
    compression_ratio = 0.0
    if serialized_size_bytes > 0:
        compression_ratio = raw_pcm16_bytes / serialized_size_bytes

    return DemoMetrics(
        input_duration_sec=input_duration_sec,
        output_duration_sec=output_duration_sec,
        token_count=token_count,
        serialized_size_bytes=serialized_size_bytes,
        codec_bitrate_kbps=codec_bitrate_kbps,
        effective_bitrate_kbps=effective_bitrate_kbps,
        compression_ratio_vs_pcm16=compression_ratio,
        encode_time_sec=encode_time_sec,
        decode_time_sec=decode_time_sec,
        theoretical_transfer_time_sec=theoretical_transfer_time_sec,
        channel_kbps=channel_kbps,
        latency_ms=latency_ms,
        packet_count=packet_count,
        packet_duration_ms=packet_duration_ms,
    )


def build_codec_metrics(
    *,
    input_duration_sec: float,
    output_duration_sec: float,
    serialized_size_bytes: int,
    encode_time_sec: float,
    decode_time_sec: float,
    theoretical_transfer_time_sec: float,
    channel_kbps: float,
    latency_ms: int,
    **extra_fields,
) -> dict[str, float | int | str]:
    effective_bitrate_kbps = 0.0
    if input_duration_sec > 0:
        effective_bitrate_kbps = serialized_size_bytes * 8 / input_duration_sec / 1000.0

    raw_pcm16_bytes = int(input_duration_sec * TARGET_SAMPLE_RATE * PCM_SAMPLE_WIDTH_BYTES)
    compression_ratio = 0.0
    if serialized_size_bytes > 0:
        compression_ratio = raw_pcm16_bytes / serialized_size_bytes

    metrics: dict[str, float | int | str] = {
        "input_duration_sec": input_duration_sec,
        "output_duration_sec": output_duration_sec,
        "serialized_size_bytes": serialized_size_bytes,
        "effective_bitrate_kbps": effective_bitrate_kbps,
        "compression_ratio_vs_pcm16": compression_ratio,
        "encode_time_sec": encode_time_sec,
        "decode_time_sec": decode_time_sec,
        "theoretical_transfer_time_sec": theoretical_transfer_time_sec,
        "channel_kbps": channel_kbps,
        "latency_ms": latency_ms,
    }
    metrics.update(extra_fields)
    return metrics
