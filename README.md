# AI Flow Local Repro

一个基于公开 `SemantiCodec` checkpoint 的本地 CLI 原型，用来复现“有限带宽语音通信”的最小闭环：

`输入 wav -> 语义编码 -> 带宽/时延模拟 -> 语义解码 -> 输出 wav + 指标`

这个项目只做 `SemantiCodec 推理原型`，不做 GAC 训练，也不追论文指标。v1 是离线单向 loopback，不是实时双向通话系统。

## 环境

- macOS arm64
- `uv`
- Python `3.11`

项目不会使用系统自带的 `Python 3.9`。

## 安装

```bash
cd /Users/yut/Work/AI_Trans
uv python install 3.11
uv venv --python 3.11
uv sync --group dev
```

首次安装会拉取 `torch / torchaudio / semanticodec`，体积较大。

如果你的环境配置了 `SOCKS proxy`，项目已经默认依赖 `socksio`。如果是旧环境升级过来的，执行一次：

```bash
uv sync --group dev
```

这样可以避免 `Using SOCKS proxy, but the 'socksio' package is not installed` 这类下载报错。

## 首次模型下载

默认配置固定为：

- `token_rate=100`
- `semantic_vocab_size=4096`
- `device=auto`

第一次真正执行编码或解码时，`SemantiCodec` 会自动下载默认 checkpoint 到：

`~/.cache/aiflow-local-repro/semanticodec`

默认档位大约会下载：

- `encoder.ckpt`: 约 `1.34 GB`
- `decoder.ckpt`: 约 `1.04 GB`
- `codebook`: 约 `12 MB`

总量大约 `2.4 GB`，首次运行时间主要取决于网络和磁盘速度。

## 用法

### 1. 编码

```bash
uv run aiflow-repro encode input.wav artifacts/tokens.npz --token-rate 100 --vocab 4096 --device auto
```

输出的 `tokens.npz` 固定包含：

- `tokens`
- `token_rate`
- `semantic_vocab_size`
- `sample_rate`
- `duration_sec`
- `codec_bitrate_kbps`

### 2. 解码

```bash
uv run aiflow-repro decode artifacts/tokens.npz artifacts/output.wav --device auto
```

### 3. 端到端演示

```bash
uv run aiflow-repro demo input.wav artifacts/demo.wav --channel-kbps 2.0 --latency-ms 200 --metrics-json artifacts/metrics.json
```

`demo` 会额外输出一个中间文件：

- `artifacts/metrics.tokens.npz`

这样方便你复查 token 序列和序列化大小。

### 4. 和 Opus 做基线对比

```bash
uv run aiflow-repro compare input.wav --output-dir artifacts/compare --metrics-json artifacts/compare/report.json --channel-kbps 2.0 --latency-ms 200 --opus-bitrate-kbps 12
```

这个命令会同时输出：

- `artifacts/compare/semanticodec.tokens.npz`
- `artifacts/compare/semanticodec.wav`
- `artifacts/compare/opus.opus`
- `artifacts/compare/opus.wav`
- `artifacts/compare/report.json`

`report.json` 会包含两种方法的：

- 文件大小
- 有效码率
- 编码/解码耗时
- 给定链路带宽下的理论传输耗时
- 相对 PCM16 的压缩比
- 简单波形误差指标：`mae`、`rmse`、`snr_db`

### 5. 批量扫 Opus 码率并画图

主 CLI 方式：

```bash
uv run aiflow-repro compare-sweep input.wav --output-dir artifacts/compare-sweep --metrics-json artifacts/compare-sweep/report.json --opus-bitrate-kbps 2 4 6 8 12 --channel-kbps 2.0 --latency-ms 200
```

脚本方式：

```bash
uv run python scripts/compare_opus_sweep.py input.wav --output-dir artifacts/compare-sweep --metrics-json artifacts/compare-sweep/report.json --opus-bitrate-kbps 2 4 6 8 12 --channel-kbps 2.0 --latency-ms 200
```

这个批量扫参会生成：

- `report.json`
- `sweep.csv`
- `sweep.svg`
- `sweep.html`
- 一份 `semanticodec` 输出
- 每个 Opus 码率各自的 `opus` / `wav` 产物

`sweep.svg` 是静态图，`sweep.html` 是可试听页面，打开后可以直接对比：

- input reference
- semanticodec 输出
- 每个 Opus bitrate 的输出

图表部分展示：

- `bitrate -> 文件大小`
- `bitrate -> 编码/解码耗时`
- `bitrate -> 理论传输时间`

## 输出指标

`metrics.json` 默认包含：

- `input_duration_sec`
- `output_duration_sec`
- `token_count`
- `serialized_size_bytes`
- `codec_bitrate_kbps`
- `effective_bitrate_kbps`
- `compression_ratio_vs_pcm16`
- `encode_time_sec`
- `decode_time_sec`
- `theoretical_transfer_time_sec`
- `channel_kbps`
- `latency_ms`
- `packet_count`
- `packet_duration_ms`

## 设备回退

CLI 默认用 `device=auto`。

设备优先级：

1. `cuda`
2. `mps`
3. `cpu`

在这台 Mac 上通常会先尝试 `mps`。如果 `mps` 不可用，或者初始化失败，CLI 会自动回退到 `cpu`。如果你想绕过 `mps`，可以在 `encode` / `decode` 命令里显式加上：

```bash
--device cpu
```

## 范围边界

- 不包含模型训练
- 不包含真实 socket 传输
- 不包含丢包、乱序、jitter 模拟
- 不保证实时
- 主要面向 `5-10 秒` 语音样本的本地演示

如果后续需要更接近“弱网实战”的版本，下一步可以加：

- token 丢包模拟
- FEC / 重传策略
- streaming packet scheduler
- Opus / AudioDec 基线对比
