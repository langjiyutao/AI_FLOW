"""Lightweight reporting helpers for codec comparison outputs."""

from __future__ import annotations

import csv
import os
from html import escape
from pathlib import Path


def write_sweep_csv(
    *,
    semanticodec_metrics: dict[str, float | int | str],
    opus_sweep: list[dict[str, float | int | str]],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "codec",
        "bitrate_kbps",
        "serialized_size_bytes",
        "effective_bitrate_kbps",
        "encode_time_sec",
        "decode_time_sec",
        "theoretical_transfer_time_sec",
        "mae",
        "rmse",
        "snr_db",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "codec": "semanticodec",
                "bitrate_kbps": semanticodec_metrics["effective_bitrate_kbps"],
                "serialized_size_bytes": semanticodec_metrics["serialized_size_bytes"],
                "effective_bitrate_kbps": semanticodec_metrics["effective_bitrate_kbps"],
                "encode_time_sec": semanticodec_metrics["encode_time_sec"],
                "decode_time_sec": semanticodec_metrics["decode_time_sec"],
                "theoretical_transfer_time_sec": semanticodec_metrics["theoretical_transfer_time_sec"],
                "mae": semanticodec_metrics.get("mae"),
                "rmse": semanticodec_metrics.get("rmse"),
                "snr_db": semanticodec_metrics.get("snr_db"),
            }
        )
        for row in opus_sweep:
            writer.writerow(
                {
                    "codec": "opus",
                    "bitrate_kbps": row["target_bitrate_kbps"],
                    "serialized_size_bytes": row["serialized_size_bytes"],
                    "effective_bitrate_kbps": row["effective_bitrate_kbps"],
                    "encode_time_sec": row["encode_time_sec"],
                    "decode_time_sec": row["decode_time_sec"],
                    "theoretical_transfer_time_sec": row["theoretical_transfer_time_sec"],
                    "mae": row.get("mae"),
                    "rmse": row.get("rmse"),
                    "snr_db": row.get("snr_db"),
                }
            )


def _polyline_points(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _scale(value: float, src_min: float, src_max: float, dst_min: float, dst_max: float) -> float:
    if src_max == src_min:
        return (dst_min + dst_max) / 2.0
    ratio = (value - src_min) / (src_max - src_min)
    return dst_min + ratio * (dst_max - dst_min)


def _chart_svg(
    *,
    title: str,
    x_label: str,
    y_label: str,
    x_values: list[float],
    series: list[dict[str, object]],
    width: int,
    height: int,
) -> str:
    margin_left = 58
    margin_right = 18
    margin_top = 36
    margin_bottom = 42
    plot_left = margin_left
    plot_right = width - margin_right
    plot_top = margin_top
    plot_bottom = height - margin_bottom

    all_y_values: list[float] = []
    for item in series:
        all_y_values.extend(float(v) for v in item["values"])  # type: ignore[index]

    x_min = min(x_values)
    x_max = max(x_values)
    y_min = min(all_y_values)
    y_max = max(all_y_values)

    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0

    elements: list[str] = []
    elements.append(f"<rect x='0' y='0' width='{width}' height='{height}' fill='white' />")
    elements.append(
        f"<text x='{plot_left}' y='20' font-size='14' font-weight='700' fill='#111827'>{escape(title)}</text>"
    )
    elements.append(
        f"<line x1='{plot_left}' y1='{plot_bottom}' x2='{plot_right}' y2='{plot_bottom}' stroke='#9CA3AF' stroke-width='1' />"
    )
    elements.append(
        f"<line x1='{plot_left}' y1='{plot_top}' x2='{plot_left}' y2='{plot_bottom}' stroke='#9CA3AF' stroke-width='1' />"
    )

    for tick_ratio in (0.0, 0.5, 1.0):
        y_value = y_min + (y_max - y_min) * tick_ratio
        y = _scale(y_value, y_min, y_max, plot_bottom, plot_top)
        elements.append(
            f"<line x1='{plot_left}' y1='{y:.2f}' x2='{plot_right}' y2='{y:.2f}' stroke='#E5E7EB' stroke-width='1' />"
        )
        elements.append(
            f"<text x='{plot_left - 8}' y='{y + 4:.2f}' font-size='10' text-anchor='end' fill='#6B7280'>{y_value:.2f}</text>"
        )

    for x in x_values:
        scaled_x = _scale(x, x_min, x_max, plot_left, plot_right)
        elements.append(
            f"<line x1='{scaled_x:.2f}' y1='{plot_top}' x2='{scaled_x:.2f}' y2='{plot_bottom}' stroke='#F3F4F6' stroke-width='1' />"
        )
        elements.append(
            f"<text x='{scaled_x:.2f}' y='{plot_bottom + 16}' font-size='10' text-anchor='middle' fill='#6B7280'>{x:.2f}</text>"
        )

    legend_x = plot_right - 150
    legend_y = 18
    for idx, item in enumerate(series):
        color = str(item["color"])
        label = str(item["label"])
        y = legend_y + idx * 14
        elements.append(f"<circle cx='{legend_x}' cy='{y - 3}' r='4' fill='{color}' />")
        elements.append(
            f"<text x='{legend_x + 10}' y='{y}' font-size='10' fill='#374151'>{escape(label)}</text>"
        )

    for item in series:
        label = str(item["label"])
        color = str(item["color"])
        values = [float(v) for v in item["values"]]  # type: ignore[index]
        points = [
            (
                _scale(x, x_min, x_max, plot_left, plot_right),
                _scale(y, y_min, y_max, plot_bottom, plot_top),
            )
            for x, y in zip(x_values, values)
        ]
        if label.startswith("SemantiCodec"):
            px, py = points[0]
            elements.append(
                f"<circle cx='{px:.2f}' cy='{py:.2f}' r='5' fill='{color}' stroke='white' stroke-width='1.5' />"
            )
        else:
            elements.append(
                f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{_polyline_points(points)}' />"
            )
            for px, py in points:
                elements.append(
                    f"<circle cx='{px:.2f}' cy='{py:.2f}' r='3.5' fill='{color}' stroke='white' stroke-width='1' />"
                )

    elements.append(
        f"<text x='{(plot_left + plot_right) / 2:.2f}' y='{height - 8}' font-size='11' text-anchor='middle' fill='#374151'>{escape(x_label)}</text>"
    )
    elements.append(
        f"<text x='14' y='{(plot_top + plot_bottom) / 2:.2f}' font-size='11' text-anchor='middle' fill='#374151' transform='rotate(-90 14 {(plot_top + plot_bottom) / 2:.2f})'>{escape(y_label)}</text>"
    )
    return "\n".join(elements)


def write_sweep_svg(
    *,
    semanticodec_metrics: dict[str, float | int | str],
    opus_sweep: list[dict[str, float | int | str]],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    opus_bitrates = [float(item["target_bitrate_kbps"]) for item in opus_sweep]
    sem_x = float(semanticodec_metrics["effective_bitrate_kbps"])

    panel_width = 360
    panel_height = 240
    gap = 20
    total_width = panel_width * 3 + gap * 4
    total_height = panel_height + 70

    charts = [
        _chart_svg(
            title="Bitrate vs Size",
            x_label="Bitrate (kbps)",
            y_label="Size (KB)",
            x_values=[sem_x, *opus_bitrates],
            series=[
                {
                    "label": "SemantiCodec",
                    "color": "#2563EB",
                    "values": [float(semanticodec_metrics["serialized_size_bytes"]) / 1024.0],
                },
                {
                    "label": "Opus",
                    "color": "#DC2626",
                    "values": [float(item["serialized_size_bytes"]) / 1024.0 for item in opus_sweep],
                },
            ],
            width=panel_width,
            height=panel_height,
        ),
        _chart_svg(
            title="Bitrate vs Compute Time",
            x_label="Bitrate (kbps)",
            y_label="Time (s)",
            x_values=[sem_x, *opus_bitrates],
            series=[
                {
                    "label": "SemantiCodec Encode",
                    "color": "#2563EB",
                    "values": [float(semanticodec_metrics["encode_time_sec"])],
                },
                {
                    "label": "Opus Encode",
                    "color": "#DC2626",
                    "values": [float(item["encode_time_sec"]) for item in opus_sweep],
                },
                {
                    "label": "SemantiCodec Decode",
                    "color": "#1D4ED8",
                    "values": [float(semanticodec_metrics["decode_time_sec"])],
                },
                {
                    "label": "Opus Decode",
                    "color": "#F97316",
                    "values": [float(item["decode_time_sec"]) for item in opus_sweep],
                },
            ],
            width=panel_width,
            height=panel_height,
        ),
        _chart_svg(
            title="Bitrate vs Transfer Time",
            x_label="Bitrate (kbps)",
            y_label="Transfer Time (s)",
            x_values=[sem_x, *opus_bitrates],
            series=[
                {
                    "label": "SemantiCodec",
                    "color": "#2563EB",
                    "values": [float(semanticodec_metrics["theoretical_transfer_time_sec"])],
                },
                {
                    "label": "Opus",
                    "color": "#DC2626",
                    "values": [float(item["theoretical_transfer_time_sec"]) for item in opus_sweep],
                },
            ],
            width=panel_width,
            height=panel_height,
        ),
    ]

    x_positions = [gap, gap * 2 + panel_width, gap * 3 + panel_width * 2]
    svg_parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{total_width}' height='{total_height}' viewBox='0 0 {total_width} {total_height}'>",
        f"<rect x='0' y='0' width='{total_width}' height='{total_height}' fill='#F9FAFB' />",
        "<text x='20' y='28' font-size='18' font-weight='700' fill='#111827'>SemantiCodec vs Opus Bitrate Sweep</text>",
        "<text x='20' y='48' font-size='11' fill='#4B5563'>SemantiCodec uses a single fixed run; Opus points sweep the requested bitrates.</text>",
    ]
    for x, chart in zip(x_positions, charts):
        svg_parts.append(f"<g transform='translate({x}, 70)'>{chart}</g>")
    svg_parts.append("</svg>")
    output_path.write_text("\n".join(svg_parts), encoding="utf-8")


def _relpath(target: str | Path, base_dir: Path) -> str:
    return Path(os.path.relpath(Path(target).expanduser().resolve(), start=base_dir)).as_posix()


def _fmt(value: float | int | str | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return f"{value:.{digits}f}"


def write_sweep_html(
    *,
    input_reference_path: str | Path,
    semanticodec_metrics: dict[str, float | int | str],
    opus_sweep: list[dict[str, float | int | str]],
    svg_path: str | Path,
    csv_path: str | Path,
    report_json_path: str | Path,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = output_path.parent

    svg_markup = Path(svg_path).expanduser().resolve().read_text(encoding="utf-8")
    input_audio_href = _relpath(input_reference_path, base_dir)
    semanticodec_audio_href = _relpath(semanticodec_metrics["output_wav"], base_dir)
    csv_href = _relpath(csv_path, base_dir)
    json_href = _relpath(report_json_path, base_dir)
    svg_href = _relpath(svg_path, base_dir)

    summary_rows = [
        (
            "SemantiCodec",
            _fmt(semanticodec_metrics["effective_bitrate_kbps"]),
            _fmt(float(semanticodec_metrics["serialized_size_bytes"]) / 1024.0),
            _fmt(semanticodec_metrics["encode_time_sec"]),
            _fmt(semanticodec_metrics["decode_time_sec"]),
            _fmt(semanticodec_metrics["theoretical_transfer_time_sec"]),
            _fmt(semanticodec_metrics.get("rmse")),
            _fmt(semanticodec_metrics.get("snr_db")),
        )
    ]
    for item in opus_sweep:
        summary_rows.append(
            (
                f"Opus {item['target_bitrate_kbps']} kbps",
                _fmt(item["effective_bitrate_kbps"]),
                _fmt(float(item["serialized_size_bytes"]) / 1024.0),
                _fmt(item["encode_time_sec"]),
                _fmt(item["decode_time_sec"]),
                _fmt(item["theoretical_transfer_time_sec"]),
                _fmt(item.get("rmse")),
                _fmt(item.get("snr_db")),
            )
        )

    cards = [
        f"""
        <section class="audio-card">
          <h3>Input Reference</h3>
          <p class="meta">Normalized reference audio used for comparison.</p>
          <audio controls preload="none" src="{escape(input_audio_href)}"></audio>
        </section>
        """,
        f"""
        <section class="audio-card">
          <h3>SemantiCodec</h3>
          <p class="meta">effective { _fmt(semanticodec_metrics["effective_bitrate_kbps"]) } kbps, size { _fmt(float(semanticodec_metrics["serialized_size_bytes"]) / 1024.0) } KB, decode { _fmt(semanticodec_metrics["decode_time_sec"]) } s</p>
          <audio controls preload="none" src="{escape(semanticodec_audio_href)}"></audio>
        </section>
        """,
    ]
    for item in opus_sweep:
        opus_audio_href = _relpath(item["decoded_path"], base_dir)
        cards.append(
            f"""
            <section class="audio-card">
              <h3>Opus {escape(_fmt(item['target_bitrate_kbps'], digits=1))} kbps</h3>
              <p class="meta">effective { _fmt(item["effective_bitrate_kbps"]) } kbps, size { _fmt(float(item["serialized_size_bytes"]) / 1024.0) } KB, decode { _fmt(item["decode_time_sec"]) } s</p>
              <audio controls preload="none" src="{escape(opus_audio_href)}"></audio>
            </section>
            """
        )

    table_rows = []
    for name, bitrate, size_kb, enc, dec, tx, rmse, snr in summary_rows:
        table_rows.append(
            f"""
            <tr>
              <td>{escape(name)}</td>
              <td>{escape(bitrate)}</td>
              <td>{escape(size_kb)}</td>
              <td>{escape(enc)}</td>
              <td>{escape(dec)}</td>
              <td>{escape(tx)}</td>
              <td>{escape(rmse)}</td>
              <td>{escape(snr)}</td>
            </tr>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Codec Sweep Listening Report</title>
    <style>
      :root {{
        --bg: #f8fafc;
        --panel: #ffffff;
        --border: #dbe4ee;
        --text: #0f172a;
        --muted: #475569;
        --blue: #2563eb;
        --red: #dc2626;
      }}
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        background: linear-gradient(180deg, #eef4ff 0%, var(--bg) 180px);
        color: var(--text);
      }}
      main {{
        max-width: 1320px;
        margin: 0 auto;
        padding: 32px 20px 48px;
      }}
      h1 {{
        margin: 0 0 8px;
        font-size: 30px;
      }}
      .lede {{
        margin: 0 0 24px;
        color: var(--muted);
        max-width: 840px;
      }}
      .links {{
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 24px;
      }}
      .links a {{
        color: var(--blue);
        text-decoration: none;
        font-weight: 600;
      }}
      .panel {{
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 18px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.04);
        margin-bottom: 20px;
      }}
      .audio-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 14px;
      }}
      .audio-card {{
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 14px;
        background: #fbfdff;
      }}
      .audio-card h3 {{
        margin: 0 0 6px;
        font-size: 16px;
      }}
      .meta {{
        margin: 0 0 10px;
        color: var(--muted);
        font-size: 13px;
        line-height: 1.45;
      }}
      audio {{
        width: 100%;
      }}
      .table-wrap {{
        overflow-x: auto;
      }}
      table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 14px;
      }}
      th, td {{
        padding: 10px 12px;
        border-bottom: 1px solid var(--border);
        text-align: left;
        white-space: nowrap;
      }}
      th {{
        color: var(--muted);
        font-weight: 600;
      }}
      .chart-shell svg {{
        width: 100%;
        height: auto;
        display: block;
      }}
      .caption {{
        margin-top: 10px;
        color: var(--muted);
        font-size: 13px;
      }}
    </style>
  </head>
  <body>
    <main>
      <h1>Codec Sweep Listening Report</h1>
      <p class="lede">One page for quick listening and comparison. The chart keeps the bitrate, size, compute, and transfer trade-offs visible, while the players let you judge whether the semantic codec advantage is worth the extra compute cost.</p>

      <div class="links">
        <a href="{escape(svg_href)}">Open raw SVG chart</a>
        <a href="{escape(csv_href)}">Open CSV table</a>
        <a href="{escape(json_href)}">Open JSON report</a>
      </div>

      <section class="panel chart-shell">
        {svg_markup}
        <p class="caption">SemantiCodec is a single fixed operating point; Opus points sweep the requested target bitrates.</p>
      </section>

      <section class="panel">
        <h2>试听</h2>
        <div class="audio-grid">
          {"".join(cards)}
        </div>
      </section>

      <section class="panel">
        <h2>指标摘要</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Codec</th>
                <th>Effective kbps</th>
                <th>Size KB</th>
                <th>Encode s</th>
                <th>Decode s</th>
                <th>Transfer s</th>
                <th>RMSE</th>
                <th>SNR dB</th>
              </tr>
            </thead>
            <tbody>
              {"".join(table_rows)}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  </body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
