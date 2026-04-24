"""Command line interface for the local SemantiCodec prototype."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf

from .audio import normalized_audio_file
from .codec import CodecConfig, SemantiCodecAdapter
from .constants import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CHANNEL_KBPS,
    DEFAULT_DEVICE,
    DEFAULT_LATENCY_MS,
    DEFAULT_SEMANTIC_VOCAB_SIZE,
    DEFAULT_TOKEN_RATE,
    PACKET_DURATION_MS,
)
from .metrics import build_demo_metrics
from .storage import TokenBundle, estimate_codec_bitrate_kbps, load_token_bundle, save_token_bundle
from .transport import packetize_tokens, simulate_rate_limited_delivery


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiflow-repro",
        description="Local SemantiCodec CLI for low-bandwidth audio loopback demos.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    encode = subparsers.add_parser("encode", help="Encode a WAV file into a token bundle.")
    encode.add_argument("input_wav", type=Path)
    encode.add_argument("output_tokens", type=Path)
    encode.add_argument("--token-rate", type=int, default=DEFAULT_TOKEN_RATE)
    encode.add_argument("--vocab", type=int, default=DEFAULT_SEMANTIC_VOCAB_SIZE)
    encode.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default=DEFAULT_DEVICE)
    encode.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    encode.set_defaults(func=run_encode)

    decode = subparsers.add_parser("decode", help="Decode a token bundle into a WAV file.")
    decode.add_argument("input_tokens", type=Path)
    decode.add_argument("output_wav", type=Path)
    decode.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default=DEFAULT_DEVICE)
    decode.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    decode.set_defaults(func=run_decode)

    demo = subparsers.add_parser("demo", help="Run encode -> simulate -> decode and export metrics.")
    demo.add_argument("input_wav", type=Path)
    demo.add_argument("output_wav", type=Path)
    demo.add_argument("--channel-kbps", type=float, default=DEFAULT_CHANNEL_KBPS)
    demo.add_argument("--latency-ms", type=int, default=DEFAULT_LATENCY_MS)
    demo.add_argument("--metrics-json", type=Path, required=True)
    demo.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    demo.set_defaults(func=run_demo)

    return parser


def _build_adapter(
    *,
    token_rate: int,
    semantic_vocab_size: int,
    device: str,
    cache_dir: Path,
) -> SemantiCodecAdapter:
    return SemantiCodecAdapter(
        CodecConfig(
            token_rate=token_rate,
            semantic_vocab_size=semantic_vocab_size,
            device=device,
            cache_dir=cache_dir,
        )
    )


def _write_waveform(output_wav: Path, waveform, sample_rate: int) -> None:
    output_wav = output_wav.expanduser().resolve()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), waveform[0, 0], sample_rate)


def run_encode(args: argparse.Namespace) -> int:
    adapter = _build_adapter(
        token_rate=args.token_rate,
        semantic_vocab_size=args.vocab,
        device=args.device,
        cache_dir=args.cache_dir,
    )

    with normalized_audio_file(args.input_wav) as prepared:
        tokens = adapter.encode_prepared_file(prepared.path)

    bundle = TokenBundle(
        tokens=tokens,
        token_rate=args.token_rate,
        semantic_vocab_size=args.vocab,
        sample_rate=prepared.sample_rate,
        duration_sec=prepared.duration_sec,
        codec_bitrate_kbps=estimate_codec_bitrate_kbps(tokens, prepared.duration_sec, args.vocab),
    )
    serialized_size_bytes = save_token_bundle(bundle, args.output_tokens)

    print(f"Saved {bundle.token_count} tokens to {args.output_tokens.resolve()}")
    print(f"Codec bitrate: {bundle.codec_bitrate_kbps:.3f} kbps")
    print(f"Serialized size: {serialized_size_bytes} bytes")
    if adapter.active_device is not None:
        print(f"Backend device: {adapter.active_device}")
    return 0


def run_decode(args: argparse.Namespace) -> int:
    bundle = load_token_bundle(args.input_tokens)
    adapter = _build_adapter(
        token_rate=bundle.token_rate,
        semantic_vocab_size=bundle.semantic_vocab_size,
        device=args.device,
        cache_dir=args.cache_dir,
    )
    waveform = adapter.decode_tokens(bundle.tokens)
    _write_waveform(args.output_wav, waveform, bundle.sample_rate)

    print(f"Decoded audio written to {args.output_wav.resolve()}")
    if adapter.active_device is not None:
        print(f"Backend device: {adapter.active_device}")
    return 0


def run_demo(args: argparse.Namespace) -> int:
    adapter = _build_adapter(
        token_rate=DEFAULT_TOKEN_RATE,
        semantic_vocab_size=DEFAULT_SEMANTIC_VOCAB_SIZE,
        device=DEFAULT_DEVICE,
        cache_dir=args.cache_dir,
    )

    with normalized_audio_file(args.input_wav) as prepared:
        encode_start = time.perf_counter()
        tokens = adapter.encode_prepared_file(prepared.path)
        encode_time_sec = time.perf_counter() - encode_start

    bundle = TokenBundle(
        tokens=tokens,
        token_rate=DEFAULT_TOKEN_RATE,
        semantic_vocab_size=DEFAULT_SEMANTIC_VOCAB_SIZE,
        sample_rate=prepared.sample_rate,
        duration_sec=prepared.duration_sec,
        codec_bitrate_kbps=estimate_codec_bitrate_kbps(
            tokens, prepared.duration_sec, DEFAULT_SEMANTIC_VOCAB_SIZE
        ),
    )
    packets, _ = packetize_tokens(bundle, packet_duration_ms=PACKET_DURATION_MS)
    serialized_size_bytes = save_token_bundle(bundle, args.metrics_json.with_suffix(".tokens.npz"))
    transmission = simulate_rate_limited_delivery(
        packets,
        channel_kbps=args.channel_kbps,
        fixed_latency_ms=args.latency_ms,
    )

    decode_start = time.perf_counter()
    waveform = adapter.decode_tokens(transmission.reassembled_tokens)
    decode_time_sec = time.perf_counter() - decode_start

    _write_waveform(args.output_wav, waveform, bundle.sample_rate)
    output_duration_sec = waveform.shape[-1] / bundle.sample_rate

    metrics = build_demo_metrics(
        input_duration_sec=bundle.duration_sec,
        output_duration_sec=output_duration_sec,
        token_count=bundle.token_count,
        serialized_size_bytes=serialized_size_bytes,
        codec_bitrate_kbps=bundle.codec_bitrate_kbps,
        encode_time_sec=encode_time_sec,
        decode_time_sec=decode_time_sec,
        theoretical_transfer_time_sec=transmission.theoretical_transfer_time_sec,
        channel_kbps=args.channel_kbps,
        latency_ms=args.latency_ms,
        packet_count=transmission.packet_count,
        packet_duration_ms=PACKET_DURATION_MS,
    )

    args.metrics_json = args.metrics_json.expanduser().resolve()
    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")

    print(f"Demo audio written to {args.output_wav.resolve()}")
    print(f"Metrics written to {args.metrics_json}")
    print(f"Intermediate token bundle written to {args.metrics_json.with_suffix('.tokens.npz')}")
    if adapter.active_device is not None:
        print(f"Backend device: {adapter.active_device}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
