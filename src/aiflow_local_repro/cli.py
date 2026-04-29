"""Command line interface for the local SemantiCodec prototype."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import shutil

import soundfile as sf

from .audio import normalized_audio_file, waveform_error_metrics
from .codec import CodecConfig, SemantiCodecAdapter
from .constants import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CHANNEL_KBPS,
    DEFAULT_DEVICE,
    DEFAULT_LATENCY_MS,
    DEFAULT_OPUS_BITRATE_KBPS,
    DEFAULT_OPUS_SWEEP_BITRATES,
    DEFAULT_SEMANTIC_VOCAB_SIZE,
    DEFAULT_TOKEN_RATE,
    PACKET_DURATION_MS,
)
from .metrics import build_codec_metrics, build_demo_metrics
from .opus import opus_round_trip
from .reporting import write_sweep_csv, write_sweep_html, write_sweep_svg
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

    compare = subparsers.add_parser(
        "compare",
        help="Run SemantiCodec and Opus round trips on the same input and export a comparison report.",
    )
    compare.add_argument("input_wav", type=Path)
    compare.add_argument("--output-dir", type=Path, required=True)
    compare.add_argument("--metrics-json", type=Path, required=True)
    compare.add_argument("--channel-kbps", type=float, default=DEFAULT_CHANNEL_KBPS)
    compare.add_argument("--latency-ms", type=int, default=DEFAULT_LATENCY_MS)
    compare.add_argument("--opus-bitrate-kbps", type=float, default=DEFAULT_OPUS_BITRATE_KBPS)
    compare.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default=DEFAULT_DEVICE)
    compare.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    compare.set_defaults(func=run_compare)

    compare_sweep = subparsers.add_parser(
        "compare-sweep",
        help="Sweep multiple Opus bitrates against one SemantiCodec run and render a comparison chart.",
    )
    compare_sweep.add_argument("input_wav", type=Path)
    compare_sweep.add_argument("--output-dir", type=Path, required=True)
    compare_sweep.add_argument("--metrics-json", type=Path, required=True)
    compare_sweep.add_argument(
        "--opus-bitrate-kbps",
        type=float,
        nargs="+",
        default=list(DEFAULT_OPUS_SWEEP_BITRATES),
        help="One or more Opus target bitrates in kbps, e.g. --opus-bitrate-kbps 2 4 6 8 12",
    )
    compare_sweep.add_argument("--channel-kbps", type=float, default=DEFAULT_CHANNEL_KBPS)
    compare_sweep.add_argument("--latency-ms", type=int, default=DEFAULT_LATENCY_MS)
    compare_sweep.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default=DEFAULT_DEVICE)
    compare_sweep.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    compare_sweep.set_defaults(func=run_compare_sweep)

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


def _run_semanticodec_round_trip(
    *,
    input_wav: Path,
    output_wav: Path,
    tokens_output_path: Path,
    channel_kbps: float,
    latency_ms: int,
    cache_dir: Path,
    device: str,
    token_rate: int = DEFAULT_TOKEN_RATE,
    semantic_vocab_size: int = DEFAULT_SEMANTIC_VOCAB_SIZE,
) -> dict[str, float | int | str]:
    adapter = _build_adapter(
        token_rate=token_rate,
        semantic_vocab_size=semantic_vocab_size,
        device=device,
        cache_dir=cache_dir,
    )

    with normalized_audio_file(input_wav) as prepared:
        encode_start = time.perf_counter()
        tokens = adapter.encode_prepared_file(prepared.path)
        encode_time_sec = time.perf_counter() - encode_start

        bundle = TokenBundle(
            tokens=tokens,
            token_rate=token_rate,
            semantic_vocab_size=semantic_vocab_size,
            sample_rate=prepared.sample_rate,
            duration_sec=prepared.duration_sec,
            codec_bitrate_kbps=estimate_codec_bitrate_kbps(
                tokens, prepared.duration_sec, semantic_vocab_size
            ),
        )
        packets, _ = packetize_tokens(bundle, packet_duration_ms=PACKET_DURATION_MS)
        serialized_size_bytes = save_token_bundle(bundle, tokens_output_path)
        transmission = simulate_rate_limited_delivery(
            packets,
            channel_kbps=channel_kbps,
            fixed_latency_ms=latency_ms,
        )

        decode_start = time.perf_counter()
        waveform = adapter.decode_tokens(transmission.reassembled_tokens)
        decode_time_sec = time.perf_counter() - decode_start
        _write_waveform(output_wav, waveform, bundle.sample_rate)
        output_duration_sec = waveform.shape[-1] / bundle.sample_rate

    return build_codec_metrics(
        input_duration_sec=bundle.duration_sec,
        output_duration_sec=output_duration_sec,
        serialized_size_bytes=serialized_size_bytes,
        encode_time_sec=encode_time_sec,
        decode_time_sec=decode_time_sec,
        theoretical_transfer_time_sec=transmission.theoretical_transfer_time_sec,
        channel_kbps=channel_kbps,
        latency_ms=latency_ms,
        token_count=bundle.token_count,
        codec_bitrate_kbps=bundle.codec_bitrate_kbps,
        packet_count=transmission.packet_count,
        packet_duration_ms=PACKET_DURATION_MS,
        backend_device=adapter.active_device or "unknown",
    )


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
    semanticodec_metrics = _run_semanticodec_round_trip(
        input_wav=args.input_wav,
        output_wav=args.output_wav,
        tokens_output_path=args.metrics_json.with_suffix(".tokens.npz"),
        channel_kbps=args.channel_kbps,
        latency_ms=args.latency_ms,
        cache_dir=args.cache_dir,
        device=DEFAULT_DEVICE,
    )

    metrics = build_demo_metrics(
        input_duration_sec=float(semanticodec_metrics["input_duration_sec"]),
        output_duration_sec=float(semanticodec_metrics["output_duration_sec"]),
        token_count=int(semanticodec_metrics["token_count"]),
        serialized_size_bytes=int(semanticodec_metrics["serialized_size_bytes"]),
        codec_bitrate_kbps=float(semanticodec_metrics["codec_bitrate_kbps"]),
        encode_time_sec=float(semanticodec_metrics["encode_time_sec"]),
        decode_time_sec=float(semanticodec_metrics["decode_time_sec"]),
        theoretical_transfer_time_sec=float(semanticodec_metrics["theoretical_transfer_time_sec"]),
        channel_kbps=float(semanticodec_metrics["channel_kbps"]),
        latency_ms=int(semanticodec_metrics["latency_ms"]),
        packet_count=int(semanticodec_metrics["packet_count"]),
        packet_duration_ms=int(semanticodec_metrics["packet_duration_ms"]),
    )

    args.metrics_json = args.metrics_json.expanduser().resolve()
    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")

    print(f"Demo audio written to {args.output_wav.resolve()}")
    print(f"Metrics written to {args.metrics_json}")
    print(f"Intermediate token bundle written to {args.metrics_json.with_suffix('.tokens.npz')}")
    print(f"Backend device: {semanticodec_metrics['backend_device']}")
    return 0


def run_compare(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = args.metrics_json.expanduser().resolve()
    metrics_json.parent.mkdir(parents=True, exist_ok=True)

    semanticodec_wav = output_dir / "semanticodec.wav"
    semanticodec_tokens = output_dir / "semanticodec.tokens.npz"

    semanticodec_metrics = _run_semanticodec_round_trip(
        input_wav=args.input_wav,
        output_wav=semanticodec_wav,
        tokens_output_path=semanticodec_tokens,
        channel_kbps=args.channel_kbps,
        latency_ms=args.latency_ms,
        cache_dir=args.cache_dir,
        device=args.device,
    )
    semanticodec_metrics.update(
        waveform_error_metrics(args.input_wav, semanticodec_wav)
    )

    with normalized_audio_file(args.input_wav) as prepared:
        opus_path, opus_wav, opus_encode_time_sec, opus_decode_time_sec, opus_output_duration_sec = (
            opus_round_trip(
                input_wav=prepared.path,
                output_dir=output_dir,
                bitrate_kbps=args.opus_bitrate_kbps,
                sample_rate=prepared.sample_rate,
            )
        )
        opus_size_bytes = opus_path.stat().st_size
        opus_transfer_time_sec = opus_size_bytes * 8 / (args.channel_kbps * 1000.0) + (
            args.latency_ms / 1000.0
        )
        opus_metrics = build_codec_metrics(
            input_duration_sec=prepared.duration_sec,
            output_duration_sec=opus_output_duration_sec,
            serialized_size_bytes=opus_size_bytes,
            encode_time_sec=opus_encode_time_sec,
            decode_time_sec=opus_decode_time_sec,
            theoretical_transfer_time_sec=opus_transfer_time_sec,
            channel_kbps=args.channel_kbps,
            latency_ms=args.latency_ms,
            target_bitrate_kbps=args.opus_bitrate_kbps,
            encoded_path=str(opus_path),
            decoded_path=str(opus_wav),
        )
    opus_metrics.update(waveform_error_metrics(args.input_wav, opus_wav))

    semanticodec_size = float(semanticodec_metrics["serialized_size_bytes"])
    semanticodec_encode = float(semanticodec_metrics["encode_time_sec"])
    semanticodec_decode = float(semanticodec_metrics["decode_time_sec"])

    report = {
        "input": {
            "path": str(args.input_wav.expanduser().resolve()),
        },
        "semanticodec": {
            **semanticodec_metrics,
            "tokens_path": str(semanticodec_tokens),
            "output_wav": str(semanticodec_wav),
        },
        "opus": {
            **opus_metrics,
        },
        "comparison": {
            "size_ratio_opus_over_semanticodec": (
                float(opus_metrics["serialized_size_bytes"]) / semanticodec_size
                if semanticodec_size > 0
                else None
            ),
            "encode_time_ratio_opus_over_semanticodec": (
                float(opus_metrics["encode_time_sec"]) / semanticodec_encode
                if semanticodec_encode > 0
                else None
            ),
            "decode_time_ratio_opus_over_semanticodec": (
                float(opus_metrics["decode_time_sec"]) / semanticodec_decode
                if semanticodec_decode > 0
                else None
            ),
        },
    }

    metrics_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SemantiCodec output: {semanticodec_wav}")
    print(f"SemantiCodec tokens: {semanticodec_tokens}")
    print(f"Opus bitstream: {output_dir / 'opus.opus'}")
    print(f"Opus output: {output_dir / 'opus.wav'}")
    print(f"Comparison report: {metrics_json}")
    return 0


def _slugify_bitrate(value: float) -> str:
    text = f"{value:g}"
    return text.replace(".", "_")


def run_compare_sweep(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = args.metrics_json.expanduser().resolve()
    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sweep.csv"
    svg_path = output_dir / "sweep.svg"
    html_path = output_dir / "sweep.html"
    input_reference_path = output_dir / "input-reference.wav"

    semanticodec_wav = output_dir / "semanticodec.wav"
    semanticodec_tokens = output_dir / "semanticodec.tokens.npz"
    semanticodec_metrics = _run_semanticodec_round_trip(
        input_wav=args.input_wav,
        output_wav=semanticodec_wav,
        tokens_output_path=semanticodec_tokens,
        channel_kbps=args.channel_kbps,
        latency_ms=args.latency_ms,
        cache_dir=args.cache_dir,
        device=args.device,
    )
    semanticodec_metrics.update(waveform_error_metrics(args.input_wav, semanticodec_wav))

    opus_sweep: list[dict[str, float | int | str]] = []
    with normalized_audio_file(args.input_wav) as prepared:
        shutil.copyfile(prepared.path, input_reference_path)
        for bitrate in args.opus_bitrate_kbps:
            bitrate_slug = _slugify_bitrate(float(bitrate))
            bitrate_dir = output_dir / f"opus_{bitrate_slug}kbps"
            opus_path, opus_wav, opus_encode_time_sec, opus_decode_time_sec, opus_output_duration_sec = (
                opus_round_trip(
                    input_wav=prepared.path,
                    output_dir=bitrate_dir,
                    bitrate_kbps=float(bitrate),
                    sample_rate=prepared.sample_rate,
                )
            )
            opus_size_bytes = opus_path.stat().st_size
            opus_transfer_time_sec = opus_size_bytes * 8 / (args.channel_kbps * 1000.0) + (
                args.latency_ms / 1000.0
            )
            opus_metrics = build_codec_metrics(
                input_duration_sec=prepared.duration_sec,
                output_duration_sec=opus_output_duration_sec,
                serialized_size_bytes=opus_size_bytes,
                encode_time_sec=opus_encode_time_sec,
                decode_time_sec=opus_decode_time_sec,
                theoretical_transfer_time_sec=opus_transfer_time_sec,
                channel_kbps=args.channel_kbps,
                latency_ms=args.latency_ms,
                target_bitrate_kbps=float(bitrate),
                encoded_path=str(opus_path),
                decoded_path=str(opus_wav),
            )
            opus_metrics.update(waveform_error_metrics(args.input_wav, opus_wav))
            opus_sweep.append(opus_metrics)

    opus_sweep.sort(key=lambda item: float(item["target_bitrate_kbps"]))
    report = {
        "input": {
            "path": str(args.input_wav.expanduser().resolve()),
        },
        "semanticodec": {
            **semanticodec_metrics,
            "tokens_path": str(semanticodec_tokens),
            "output_wav": str(semanticodec_wav),
        },
        "opus_sweep": opus_sweep,
    }

    metrics_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_sweep_csv(
        semanticodec_metrics=semanticodec_metrics,
        opus_sweep=opus_sweep,
        output_path=csv_path,
    )
    write_sweep_svg(
        semanticodec_metrics=semanticodec_metrics,
        opus_sweep=opus_sweep,
        output_path=svg_path,
    )
    write_sweep_html(
        input_reference_path=input_reference_path,
        semanticodec_metrics={
            **semanticodec_metrics,
            "output_wav": str(semanticodec_wav),
        },
        opus_sweep=opus_sweep,
        svg_path=svg_path,
        csv_path=csv_path,
        report_json_path=metrics_json,
        output_path=html_path,
    )

    print(f"SemantiCodec output: {semanticodec_wav}")
    print(f"SemantiCodec tokens: {semanticodec_tokens}")
    print(f"Sweep report: {metrics_json}")
    print(f"Sweep CSV: {csv_path}")
    print(f"Sweep chart: {svg_path}")
    print(f"Sweep page: {html_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
