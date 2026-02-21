#!/usr/bin/env python3
"""Generate a graphical HTML report for LeRobot-style dataset roots.

Example:
    python runner/utils/data_report.py \
      --source teleop-sim=/fsx/foundry-dvc/data/gold/teleop-sim \
      --source teleop-real=/fsx/foundry-dvc/data/gold/teleop-real \
      --output teleop_data_report.html
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

try:
    import yaml  # type: ignore
except ModuleNotFoundError:
    yaml = None

DEFAULT_SOURCES = [
    ("teleop-sim", "/fsx/foundry-dvc/data/gold/teleop-sim"),
    ("teleop-real", "/fsx/foundry-dvc/data/gold/teleop-real"),
]


@dataclass
class DatasetRecord:
    source: str
    source_root: str
    dataset_path: str
    version: str
    resolution: str
    task: str
    episodes: int
    frames: int
    fps: int | None
    robot_type: str | None
    total_videos: int | None
    total_tasks: int | None


def _fmt_num(value: int | float) -> str:
    return f"{value:,}"


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_sources(args_sources: list[str] | None) -> list[tuple[str, str]]:
    if not args_sources:
        return DEFAULT_SOURCES
    sources: list[tuple[str, str]] = []
    for item in args_sources:
        if "=" not in item:
            raise ValueError(f"--source must be NAME=PATH, got: {item}")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"--source must be NAME=PATH, got: {item}")
        sources.append((name, path))
    return sources


def _load_json(path: Path) -> dict | None:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _infer_version_resolution(dataset_dir: Path, source_root: Path) -> tuple[str, str]:
    try:
        parts = dataset_dir.relative_to(source_root).parts
    except ValueError:
        parts = dataset_dir.parts

    version = parts[0] if parts else "unknown"
    resolution = "unknown"
    for part in parts:
        if part.isdigit():
            resolution = part
            break
    return version, resolution


def _resolution_rank(resolution: str) -> tuple[int, str]:
    if resolution.isdigit():
        return (int(resolution), resolution)
    return (-1, resolution)


def _provider_from_path(path: str) -> str:
    lower = path.lower()
    if "egodex" in lower:
        return "egodex"
    if "vitra" in lower:
        return "vitra"
    return "other"


def _scan_dataset_dir(source_name: str, source_root: str, dataset_dir: Path) -> list[DatasetRecord]:
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.exists():
        return []
    info = _load_json(info_path)
    if info is None:
        print(f"WARNING: could not parse JSON: {info_path}")
        return []
    version, resolution = _infer_version_resolution(dataset_dir, Path(source_root))
    return [
        DatasetRecord(
            source=source_name,
            source_root=source_root,
            dataset_path=str(dataset_dir),
            version=version,
            resolution=resolution,
            task=dataset_dir.name,
            episodes=_safe_int(info.get("total_episodes"), default=0),
            frames=_safe_int(info.get("total_frames"), default=0),
            fps=_safe_int(info.get("fps"), default=0) or None,
            robot_type=info.get("robot_type"),
            total_videos=_safe_int(info.get("total_videos"), default=0) or None,
            total_tasks=_safe_int(info.get("total_tasks"), default=0) or None,
        )
    ]


def scan_source(source_name: str, root_path: str) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    root = Path(root_path)
    if not root.exists():
        print(f"WARNING: source path does not exist: {root_path}")
        return records

    for dirpath, dirnames, _ in os.walk(root):
        current = Path(dirpath)
        if (current / "meta" / "info.json").exists():
            records.extend(_scan_dataset_dir(source_name=source_name, source_root=str(root), dataset_dir=current))
            # Prevent descending into data/videos folders for this dataset.
            dirnames[:] = []
    return records


def scan_explicit_paths(source_name: str, paths: list[str], source_root: str) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    seen_dirs: set[str] = set()
    for item in paths:
        p = Path(item)
        if not p.exists():
            print(f"WARNING: configured dataset path does not exist: {item}")
            continue
        if p.is_dir() and (p / "meta" / "info.json").exists():
            key = str(p.resolve())
            if key not in seen_dirs:
                records.extend(_scan_dataset_dir(source_name=source_name, source_root=source_root, dataset_dir=p))
                seen_dirs.add(key)
            continue
        if not p.is_dir():
            print(f"WARNING: configured path is not a directory: {item}")
            continue
        for dirpath, dirnames, _ in os.walk(p):
            current = Path(dirpath)
            if (current / "meta" / "info.json").exists():
                key = str(current.resolve())
                if key not in seen_dirs:
                    records.extend(
                        _scan_dataset_dir(
                            source_name=source_name,
                            source_root=source_root,
                            dataset_dir=current,
                        )
                    )
                    seen_dirs.add(key)
                dirnames[:] = []
    return records


def load_sources_from_config(config_path: str) -> list[tuple[str, list[str]]]:
    p = Path(config_path)
    text = p.read_text()
    grouped: dict[str, list[str]] = {}

    if yaml is not None:
        raw = yaml.safe_load(text)
        datasets = raw.get("data", {}).get("datasets", [])
        for entry in datasets:
            tag = str(entry.get("embodiment_tag", "unknown"))
            for ds_path in entry.get("dataset_paths", []) or []:
                ds_path_str = str(ds_path)
                provider = _provider_from_path(ds_path_str)
                source_name = f"{p.stem}:{provider}:{tag}"
                grouped.setdefault(source_name, [])
                grouped[source_name].append(ds_path_str)
        return list(grouped.items())

    in_dataset_paths = False
    pending_paths: list[str] = []

    def flush(tag_name: str) -> None:
        if not pending_paths:
            return
        for ds_path in pending_paths:
            provider = _provider_from_path(ds_path)
            source_name = f"{p.stem}:{provider}:{tag_name}"
            grouped.setdefault(source_name, [])
            grouped[source_name].append(ds_path)

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^\s*-\s*dataset_paths\s*:\s*$", line):
            flush("unknown")
            pending_paths = []
            in_dataset_paths = True
            continue
        if re.match(r"^\s*-\s*[A-Za-z_]+\s*:", line) and not re.match(r"^\s*-\s*/", line):
            flush("unknown")
            pending_paths = []
            in_dataset_paths = False
            continue
        if in_dataset_paths and re.match(r"^\s*embodiment_tag\s*:", line):
            tag = line.split(":", 1)[1].strip() or "unknown"
            flush(tag)
            pending_paths = []
            in_dataset_paths = False
            continue
        if in_dataset_paths and re.match(r"^\s*-\s*/", line):
            ds_path = line.split("-", 1)[1].strip()
            pending_paths.append(ds_path)
    flush("unknown")
    return list(grouped.items())


def dedupe_by_task(records: list[DatasetRecord]) -> tuple[list[DatasetRecord], int]:
    chosen: dict[tuple[str, str, str], DatasetRecord] = {}
    skipped = 0
    for rec in records:
        key = (rec.source, rec.version, rec.task)
        existing = chosen.get(key)
        if existing is None:
            chosen[key] = rec
            continue
        if _resolution_rank(rec.resolution) > _resolution_rank(existing.resolution):
            chosen[key] = rec
            skipped += 1
        else:
            skipped += 1
    return list(chosen.values()), skipped


def render_bar_chart_svg(
    title: str,
    items: list[tuple[str, int]],
    width: int = 980,
    top_n: int | None = None,
) -> str:
    rows = items[:top_n] if top_n else items
    if not rows:
        return f"<h3>{html.escape(title)}</h3><p>No data.</p>"

    max_value = max(v for _, v in rows) or 1
    left = 320
    right = 140
    bar_w = width - left - right
    row_h = 24
    gap = 10
    top = 20
    height = top + len(rows) * (row_h + gap) + 20

    svg = [
        f"<h3>{html.escape(title)}</h3>",
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
    ]
    for idx, (label, value) in enumerate(rows):
        y = top + idx * (row_h + gap)
        w = int((value / max_value) * bar_w)
        label_safe = html.escape(label)
        value_str = _fmt_num(value)
        svg.append(f'<text x="10" y="{y + 16}" class="axis-label">{label_safe}</text>')
        svg.append(f'<rect x="{left}" y="{y}" width="{w}" height="{row_h}" rx="4" class="bar" />')
        svg.append(f'<text x="{left + w + 8}" y="{y + 16}" class="value-label">{value_str}</text>')
    svg.append("</svg>")
    return "".join(svg)


def render_pie_chart_svg(title: str, items: list[tuple[str, int]], width: int = 980) -> str:
    rows = [(k, v) for k, v in items if v > 0]
    if not rows:
        return f"<h3>{html.escape(title)}</h3><p>No data.</p>"

    total = sum(v for _, v in rows)
    radius = 145
    cx = 200
    cy = 190
    legend_x = 390
    row_h = 26
    height = max(420, 70 + len(rows) * row_h)
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f",
    ]

    svg = [
        f"<h3>{html.escape(title)}</h3>",
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
    ]

    start = -math.pi / 2.0
    for idx, (label, value) in enumerate(rows):
        frac = value / total
        end = start + frac * 2.0 * math.pi
        x1 = cx + radius * math.cos(start)
        y1 = cy + radius * math.sin(start)
        x2 = cx + radius * math.cos(end)
        y2 = cy + radius * math.sin(end)
        large_arc = 1 if (end - start) > math.pi else 0
        color = palette[idx % len(palette)]
        path = (
            f"M {cx:.2f} {cy:.2f} "
            f"L {x1:.2f} {y1:.2f} "
            f"A {radius} {radius} 0 {large_arc} 1 {x2:.2f} {y2:.2f} Z"
        )
        svg.append(f'<path d="{path}" fill="{color}" stroke="#ffffff" stroke-width="1" />')

        y = 34 + idx * row_h
        pct = 100.0 * frac
        safe_label = html.escape(label)
        svg.append(f'<rect x="{legend_x}" y="{y - 11}" width="12" height="12" fill="{color}" />')
        svg.append(
            f'<text x="{legend_x + 20}" y="{y}" class="value-label">{safe_label}: {_fmt_num(value)} ({pct:.1f}%)</text>'
        )
        start = end

    svg.append(
        f'<circle cx="{cx}" cy="{cy}" r="62" fill="#ffffff" />'
        f'<text x="{cx}" y="{cy - 6}" text-anchor="middle" class="axis-label">Total</text>'
        f'<text x="{cx}" y="{cy + 16}" text-anchor="middle" class="value-label">{_fmt_num(total)}</text>'
    )
    svg.append("</svg>")
    return "".join(svg)


def build_html_report(
    source_rows: list[dict],
    resolution_rows: dict[str, list[dict]],
    top_task_rows: dict[str, list[tuple[str, int]]],
    used_all_resolutions: bool,
    scanned_count: int,
    skipped_duplicates: int,
) -> str:
    lines: list[str] = []
    lines.append("<!doctype html>")
    lines.append('<html lang="en"><head><meta charset="utf-8">')
    lines.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
    lines.append("<title>Dataset Coverage Report</title>")
    lines.append(
        """
<style>
  :root { --bg:#f4f6f8; --card:#ffffff; --text:#1b1f23; --muted:#5f6b7a; --bar:#1f77b4; --line:#d8dee4; }
  body { margin:0; padding:28px; background:var(--bg); color:var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
  .wrap { max-width:1200px; margin:0 auto; }
  h1 { margin:0 0 6px 0; font-size:30px; }
  h2 { margin:28px 0 12px 0; font-size:22px; }
  h3 { margin:18px 0 8px 0; font-size:16px; }
  p, li { color:var(--muted); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin:16px 0; }
  table { border-collapse:collapse; width:100%; background:var(--card); border:1px solid var(--line); border-radius:8px; overflow:hidden; }
  th, td { border-bottom:1px solid var(--line); padding:10px 12px; text-align:left; font-size:14px; }
  th { background:#f8fafc; font-weight:600; }
  tr:last-child td { border-bottom:none; }
  .axis-label { fill:#2d3748; font-size:12px; }
  .value-label { fill:#4a5568; font-size:12px; }
  .bar { fill:var(--bar); opacity:0.9; }
</style>
"""
    )
    lines.append("</head><body><div class='wrap'>")
    lines.append("<h1>Dataset Coverage Report</h1>")
    mode = "all resolutions" if used_all_resolutions else "highest resolution only per (source, version, task)"
    lines.append(
        f"<p>Scan mode: <strong>{html.escape(mode)}</strong>. "
        f"Scanned dataset folders: <strong>{_fmt_num(scanned_count)}</strong>. "
        f"Skipped duplicates: <strong>{_fmt_num(skipped_duplicates)}</strong>.</p>"
    )

    lines.append("<h2>Source Summary</h2>")
    lines.append("<table><thead><tr><th>Source</th><th>Datasets</th><th>Tasks</th><th>Episodes</th><th>Frames</th><th>Avg Frames / Episode</th></tr></thead><tbody>")
    for row in source_rows:
        lines.append(
            "<tr>"
            f"<td>{html.escape(row['source'])}</td>"
            f"<td>{_fmt_num(row['datasets'])}</td>"
            f"<td>{_fmt_num(row['tasks'])}</td>"
            f"<td>{_fmt_num(row['episodes'])}</td>"
            f"<td>{_fmt_num(row['frames'])}</td>"
            f"<td>{row['avg_frames_per_episode']:.2f}</td>"
            "</tr>"
        )
    lines.append("</tbody></table>")

    lines.append("<div class='card'>")
    lines.append(render_pie_chart_svg("Episode share by source", [(r["source"], r["episodes"]) for r in source_rows]))
    lines.append(render_bar_chart_svg("Episodes by source", [(r["source"], r["episodes"]) for r in source_rows]))
    lines.append(render_bar_chart_svg("Frames by source", [(r["source"], r["frames"]) for r in source_rows]))
    lines.append("</div>")

    lines.append("<h2>Per-Source Top Tasks (Episodes)</h2>")
    for source_name, rows in top_task_rows.items():
        lines.append("<div class='card'>")
        lines.append(render_bar_chart_svg(f"{source_name}: top tasks", rows, top_n=20))
        lines.append("</div>")

    lines.append("<h2>Resolution Breakdown</h2>")
    for source_name, rows in resolution_rows.items():
        lines.append(f"<h3>{html.escape(source_name)}</h3>")
        lines.append("<table><thead><tr><th>Resolution</th><th>Datasets</th><th>Episodes</th><th>Frames</th></tr></thead><tbody>")
        for row in rows:
            lines.append(
                "<tr>"
                f"<td>{html.escape(row['resolution'])}</td>"
                f"<td>{_fmt_num(row['datasets'])}</td>"
                f"<td>{_fmt_num(row['episodes'])}</td>"
                f"<td>{_fmt_num(row['frames'])}</td>"
                "</tr>"
            )
        lines.append("</tbody></table>")

    lines.append("</div></body></html>")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate graphical dataset coverage report (HTML).")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Data source in NAME=PATH format. Repeat for multiple sources.",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="Training YAML config path. All dataset_paths from data.datasets are included.",
    )
    parser.add_argument("--all-resolutions", action="store_true", help="Include all resolutions (can double-count same task).")
    parser.add_argument("-o", "--output", default="data_report.html", help="Output HTML file path.")
    parser.add_argument("--json-out", default="", help="Optional path to save raw aggregated stats as JSON.")
    args = parser.parse_args()

    sources = _parse_sources(args.source)

    all_records: list[DatasetRecord] = []
    for name, path in sources:
        all_records.extend(scan_source(name, path))
    for cfg in args.config:
        for cfg_source_name, cfg_paths in load_sources_from_config(cfg):
            all_records.extend(
                scan_explicit_paths(
                    source_name=cfg_source_name,
                    paths=cfg_paths,
                    source_root=str(Path(cfg).parent),
                )
            )
            sources.append((cfg_source_name, f"from_config:{cfg}"))

    scanned_count = len(all_records)
    skipped_duplicates = 0
    selected_records = all_records
    if not args.all_resolutions:
        selected_records, skipped_duplicates = dedupe_by_task(all_records)

    source_rows: list[dict] = []
    resolution_rows: dict[str, list[dict]] = {}
    top_task_rows: dict[str, list[tuple[str, int]]] = {}

    for source_name, _ in sources:
        recs = [r for r in selected_records if r.source == source_name]
        tasks = {f"{r.version}/{r.task}" for r in recs}
        episodes = sum(r.episodes for r in recs)
        frames = sum(r.frames for r in recs)
        avg = (frames / episodes) if episodes else 0.0
        source_rows.append(
            {
                "source": source_name,
                "datasets": len(recs),
                "tasks": len(tasks),
                "episodes": episodes,
                "frames": frames,
                "avg_frames_per_episode": avg,
            }
        )

        per_resolution: dict[str, dict] = {}
        for r in recs:
            bucket = per_resolution.setdefault(
                r.resolution,
                {"resolution": r.resolution, "datasets": 0, "episodes": 0, "frames": 0},
            )
            bucket["datasets"] += 1
            bucket["episodes"] += r.episodes
            bucket["frames"] += r.frames
        resolution_rows[source_name] = sorted(
            per_resolution.values(),
            key=lambda x: _resolution_rank(str(x["resolution"])),
            reverse=True,
        )

        per_task_episodes: dict[str, int] = {}
        for r in recs:
            key = f"{r.version}/{r.task}"
            per_task_episodes[key] = per_task_episodes.get(key, 0) + r.episodes
        top_task_rows[source_name] = sorted(
            per_task_episodes.items(),
            key=lambda x: x[1],
            reverse=True,
        )

    source_rows.sort(key=lambda x: x["episodes"], reverse=True)
    html_report = build_html_report(
        source_rows=source_rows,
        resolution_rows=resolution_rows,
        top_task_rows=top_task_rows,
        used_all_resolutions=args.all_resolutions,
        scanned_count=scanned_count,
        skipped_duplicates=skipped_duplicates,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_report)
    print(f"Wrote HTML report to: {output_path}")

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sources": sources,
            "scanned_count": scanned_count,
            "skipped_duplicates": skipped_duplicates,
            "all_resolutions": args.all_resolutions,
            "source_summary": source_rows,
            "resolution_breakdown": resolution_rows,
            "top_tasks": {k: [{"task": t, "episodes": e} for t, e in v] for k, v in top_task_rows.items()},
        }
        json_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote JSON stats to: {json_path}")


if __name__ == "__main__":
    main()
