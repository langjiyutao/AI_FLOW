"""Simple packetization and rate-limited link simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .constants import PACKET_DURATION_MS
from .storage import TokenBundle, normalize_tokens_array


@dataclass(frozen=True)
class Packet:
    index: int
    frame_start: int
    frame_stop: int
    media_time_sec: float
    payload_bytes: int
    tokens: np.ndarray


@dataclass(frozen=True)
class TransmissionResult:
    reassembled_tokens: np.ndarray
    packet_count: int
    frames_per_packet: int
    theoretical_transfer_time_sec: float
    total_payload_bytes: int


def packetize_tokens(
    bundle: TokenBundle,
    packet_duration_ms: int = PACKET_DURATION_MS,
) -> tuple[list[Packet], int]:
    tokens = normalize_tokens_array(bundle.tokens)
    if bundle.duration_sec <= 0:
        raise ValueError("Input duration must be positive.")

    frames_per_second = tokens.shape[1] / bundle.duration_sec
    frames_per_packet = max(
        1,
        int(round(frames_per_second * (packet_duration_ms / 1000.0))),
    )

    packets: list[Packet] = []
    for frame_start in range(0, tokens.shape[1], frames_per_packet):
        frame_stop = min(tokens.shape[1], frame_start + frames_per_packet)
        token_slice = tokens[:, frame_start:frame_stop, :]
        media_time_sec = frame_start / frames_per_second
        packets.append(
            Packet(
                index=len(packets),
                frame_start=frame_start,
                frame_stop=frame_stop,
                media_time_sec=media_time_sec,
                payload_bytes=int(token_slice.nbytes),
                tokens=token_slice,
            )
        )
    return packets, frames_per_packet


def simulate_rate_limited_delivery(
    packets: list[Packet],
    channel_kbps: float,
    fixed_latency_ms: int,
) -> TransmissionResult:
    if channel_kbps <= 0:
        raise ValueError("channel_kbps must be greater than 0.")

    latency_sec = fixed_latency_ms / 1000.0
    send_cursor_sec = 0.0
    arrivals: list[float] = []

    for packet in packets:
        send_start_sec = max(send_cursor_sec, packet.media_time_sec)
        transmit_sec = packet.payload_bytes * 8 / (channel_kbps * 1000.0)
        send_cursor_sec = send_start_sec + transmit_sec
        arrivals.append(send_cursor_sec + latency_sec)

    if packets:
        reassembled = np.concatenate([packet.tokens for packet in packets], axis=1)
        frames_per_packet = max(1, packets[0].frame_stop - packets[0].frame_start)
        total_payload_bytes = int(sum(packet.payload_bytes for packet in packets))
        theoretical_transfer_time_sec = float(arrivals[-1])
    else:
        reassembled = np.empty((1, 0, 2), dtype=np.int32)
        frames_per_packet = 0
        total_payload_bytes = 0
        theoretical_transfer_time_sec = latency_sec

    return TransmissionResult(
        reassembled_tokens=reassembled,
        packet_count=len(packets),
        frames_per_packet=frames_per_packet,
        theoretical_transfer_time_sec=theoretical_transfer_time_sec,
        total_payload_bytes=total_payload_bytes,
    )
