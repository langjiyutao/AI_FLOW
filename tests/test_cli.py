from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from aiflow_local_repro import cli
from aiflow_local_repro.storage import load_token_bundle


class FakeSemantiCodec:
    def __init__(self, token_rate: int, semantic_vocab_size: int, cache_path: str):
        self.token_rate = token_rate
        self.semantic_vocab_size = semantic_vocab_size
        self.cache_path = cache_path
        self.device = torch.device("cpu")

    def encode(self, filepath: str):
        samples, sample_rate = sf.read(filepath, always_2d=False)
        duration_sec = len(samples) / sample_rate
        frame_count = max(1, round(duration_sec * 50))
        values = np.arange(frame_count * 2, dtype=np.int64).reshape(1, frame_count, 2)
        return torch.from_numpy(values % self.semantic_vocab_size)

    def decode(self, tokens):
        frame_count = int(tokens.shape[1])
        sample_count = frame_count * 320
        t = torch.arange(sample_count, dtype=torch.float32) / 16_000.0
        waveform = 0.1 * torch.sin(2 * math.pi * 220.0 * t)
        return waveform.view(1, 1, -1)


def write_test_tone(path: Path, duration_sec: float = 1.0, sample_rate: int = 22_050) -> None:
    sample_count = int(duration_sec * sample_rate)
    t = np.arange(sample_count, dtype=np.float32) / sample_rate
    waveform = (0.1 * np.sin(2 * math.pi * 440.0 * t)).astype(np.float32)

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        pcm = np.int16(np.clip(waveform, -1.0, 1.0) * 32767)
        handle.writeframes(pcm.tobytes())


@pytest.fixture(autouse=True)
def fake_backend(monkeypatch):
    monkeypatch.setattr(
        "aiflow_local_repro.codec.SemantiCodecAdapter._load_backend_class",
        lambda self: FakeSemantiCodec,
    )


def test_help_shows_cli_description(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert "Local SemantiCodec CLI" in captured.out


def test_encode_and_decode_round_trip(tmp_path: Path):
    input_wav = tmp_path / "input.wav"
    tokens_path = tmp_path / "tokens.npz"
    output_wav = tmp_path / "output.wav"
    write_test_tone(input_wav)

    assert cli.main(["encode", str(input_wav), str(tokens_path), "--device", "cpu"]) == 0
    assert tokens_path.exists()

    bundle = load_token_bundle(tokens_path)
    assert bundle.sample_rate == 16_000
    assert bundle.token_rate == 100
    assert bundle.semantic_vocab_size == 4096
    assert bundle.duration_sec == pytest.approx(1.0, abs=0.05)
    assert bundle.token_count > 0

    assert cli.main(["decode", str(tokens_path), str(output_wav), "--device", "cpu"]) == 0
    assert output_wav.exists()

    waveform, sample_rate = sf.read(output_wav, always_2d=False)
    assert sample_rate == 16_000
    assert len(waveform) > 0


def test_demo_writes_metrics_and_audio(tmp_path: Path):
    input_wav = tmp_path / "input.wav"
    output_wav = tmp_path / "demo.wav"
    metrics_path = tmp_path / "metrics.json"
    write_test_tone(input_wav, duration_sec=1.2)

    assert (
        cli.main(
            [
                "demo",
                str(input_wav),
                str(output_wav),
                "--channel-kbps",
                "2.0",
                "--latency-ms",
                "200",
                "--metrics-json",
                str(metrics_path),
            ]
        )
        == 0
    )

    assert output_wav.exists()
    assert metrics_path.exists()
    assert metrics_path.with_suffix(".tokens.npz").exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["token_count"] > 0
    assert metrics["serialized_size_bytes"] > 0
    assert metrics["packet_duration_ms"] == 100
    assert metrics["theoretical_transfer_time_sec"] >= 0.2
    assert metrics["output_duration_sec"] == pytest.approx(1.2, abs=0.2)


def test_compare_writes_semanticodec_and_opus_outputs(tmp_path: Path):
    input_wav = tmp_path / "input.wav"
    output_dir = tmp_path / "compare"
    metrics_path = tmp_path / "compare.json"
    write_test_tone(input_wav, duration_sec=1.2)

    assert (
        cli.main(
            [
                "compare",
                str(input_wav),
                "--output-dir",
                str(output_dir),
                "--metrics-json",
                str(metrics_path),
                "--device",
                "cpu",
                "--opus-bitrate-kbps",
                "12",
            ]
        )
        == 0
    )

    assert (output_dir / "semanticodec.wav").exists()
    assert (output_dir / "semanticodec.tokens.npz").exists()
    assert (output_dir / "opus.opus").exists()
    assert (output_dir / "opus.wav").exists()
    assert metrics_path.exists()

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert report["semanticodec"]["token_count"] > 0
    assert report["opus"]["serialized_size_bytes"] > 0
    assert "size_ratio_opus_over_semanticodec" in report["comparison"]


def test_compare_sweep_writes_chart_and_table(tmp_path: Path):
    input_wav = tmp_path / "input.wav"
    output_dir = tmp_path / "sweep"
    metrics_path = tmp_path / "sweep.json"
    write_test_tone(input_wav, duration_sec=1.0)

    assert (
        cli.main(
            [
                "compare-sweep",
                str(input_wav),
                "--output-dir",
                str(output_dir),
                "--metrics-json",
                str(metrics_path),
                "--device",
                "cpu",
                "--opus-bitrate-kbps",
                "2",
                "4",
                "6",
            ]
        )
        == 0
    )

    assert metrics_path.exists()
    assert (output_dir / "sweep.csv").exists()
    assert (output_dir / "sweep.svg").exists()
    assert (output_dir / "sweep.html").exists()
    assert (output_dir / "input-reference.wav").exists()
    assert (output_dir / "semanticodec.wav").exists()
    assert (output_dir / "semanticodec.tokens.npz").exists()
    assert (output_dir / "opus_2kbps" / "opus.opus").exists()
    assert (output_dir / "opus_4kbps" / "opus.opus").exists()
    assert (output_dir / "opus_6kbps" / "opus.opus").exists()

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(report["opus_sweep"]) == 3
    html = (output_dir / "sweep.html").read_text(encoding="utf-8")
    assert "Codec Sweep Listening Report" in html
    assert "<audio controls" in html
