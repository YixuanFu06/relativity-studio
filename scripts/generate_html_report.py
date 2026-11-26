#!/usr/bin/env python3
"""Generate an interactive HTML report and showcase page for Relativity Studio.

Reads whatever verification artifacts exist under `exports/` (smoke test,
verify_m1..verify_m5, verify_all) and writes a self-contained HTML page
whose document title is `relativity studio`. Uses only Python 3 stdlib.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import os
from pathlib import Path
from typing import Any


CURATED_GALLERY: list[tuple[str, str, str, str]] = [
    ("smoke_test.png", "Smoke Test (4 SPP)", "Smoke Test", "1080p interactive dispatch & 4-SPP offline export verification"),
    ("verify_all/fig3_metrics_showcase_collage.png", "Spacetime & Volumetric Showcase Collage", "Showcase", "2x2 collage of Schwarzschild, Morris-Thorne Wormhole, Kerr Bloom, and Volumetric Disk"),
    ("verify_all/fig4_diagnostics_collage.png", "Diagnostics & Relativistic Kinematics Collage", "Diagnostics", "2x2 collage of acceleration heatmaps, g-factor redshift, and aberration"),
    ("verify_all/fig1_solver_ablation.svg", "M2 Solver Ablation Chart", "Charts", "RK4 fixed-step vs. Cash-Karp 4(5) adaptive geodesic integration"),
    ("verify_all/fig2_accel_ablation_1080p.svg", "M4 Acceleration Ablation Chart", "Charts", "1920x1080 4-stage empty-space skipping & leapfrog ablation"),
    ("verify_m2/m2_schwarzschild_beauty.png", "Schwarzschild Black Hole (32 SPP)", "Showcase", "Schwarzschild metric with planar equatorial accretion disk"),
    ("verify_m2/m2_wormhole_beauty.png", "Morris-Thorne Traversable Wormhole", "Showcase", "Dual-universe imaging across wormhole throat"),
    ("verify_m3/m3_kerr_a099_gfactor.png", "Kerr a/M=0.99 g-Factor Redshift Map", "Diagnostics", "Relativistic Doppler beaming & gravitational redshift diagnostic"),
    ("verify_m3/m3_aberration_beta09.png", "Relativistic Aberration (beta=0.9c)", "Diagnostics", "Moving observer aberration & headlight brightening"),
    ("verify_m4/m4_kerr_vol_beauty.png", "Kerr 3D Volumetric Disk (32 SPP)", "Showcase", "Heterogeneous 3D Keplerian-sheared fBM volumetric accretion disk"),
    ("verify_m4/m4_ablation_heatmap_stage1.png", "Step Heatmap (Stage 1: EarlyTerm)", "Diagnostics", "Ray step-count heatmap before weak-field leapfrog & occupancy grid"),
    ("verify_m4/m4_ablation_heatmap_stage3.png", "Step Heatmap (Stage 3: +Leapfrog+OccGrid)", "Diagnostics", "Ray step-count heatmap after empty-space skipping"),
    ("verify_m5/m5_aces_bloom.png", "Kerr + ACES Filmic + 5-Mip Bloom", "Showcase", "Full relativistic radiative transfer with physical HDR bloom"),
]

COMPARISONS: list[tuple[str, str, str, str, str]] = [
    (
        "Acceleration Step Heatmap: Stage 1 vs. Stage 3",
        "verify_m4/m4_ablation_heatmap_stage1.png",
        "Stage 1 (EarlyTerm)",
        "verify_m4/m4_ablation_heatmap_stage3.png",
        "Stage 3 (+Leapfrog +OccGrid)",
    ),
    (
        "Post-Processing: Linear vs. ACES + Bloom",
        "verify_m4/m4_kerr_vol_beauty.png",
        "Volumetric Disk (Pre-Bloom)",
        "verify_m5/m5_aces_bloom.png",
        "ACES Filmic + Physical Bloom",
    ),
]


def img_src(path: Path, out_dir: Path, embed: bool) -> str:
    if embed:
        ext = path.suffix.lower()
        mime = "image/svg+xml" if ext == ".svg" else "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    return os.path.relpath(path, start=out_dir).replace("\\", "/")


def read_csv_table(csv_path: Path) -> tuple[list[str], list[list[str]]]:
    if not csv_path.exists():
        return [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return [], []
    return rows[0], rows[1:]


def discover_extra_images(exports: Path, known_rel: set[str]) -> list[tuple[str, str, str, str]]:
    extras: list[tuple[str, str, str, str]] = []
    for p in sorted(exports.rglob("*.png")):
        rel = p.relative_to(exports).as_posix()
        if rel in known_rel or "/seq_" in f"/{rel}":
            continue
        cat = rel.split("/")[0] if "/" in rel else "Exports"
        extras.append((rel, p.stem.replace("_", " "), cat, rel))
    return extras


def render_table_html(title: str, headers: list[str], rows: list[list[str]]) -> str:
    if not headers:
        return ""
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="card table-card">'
        f"<h3>{html.escape(title)}</h3>"
        f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div>'
        f"</div>"
    )


def build_html(exports: Path, out_html: Path, embed: bool) -> str:
    out_dir = out_html.parent

    summary: dict[str, Any] = {}
    summary_path = exports / "verify_all" / "summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}

    known_rel = {item[0] for item in CURATED_GALLERY}
    all_items = CURATED_GALLERY + discover_extra_images(exports, known_rel)

    gallery_cards: list[str] = []
    categories: list[str] = ["All"]
    for rel, title, cat, desc in all_items:
        p = exports / rel
        if not p.exists():
            continue
        if cat not in categories:
            categories.append(cat)
        src = img_src(p, out_dir, embed)
        gallery_cards.append(
            f'<article class="gallery-card" data-category="{html.escape(cat)}" '
            f'data-src="{html.escape(src)}" data-title="{html.escape(title)}" data-desc="{html.escape(desc)}">'
            f'<div class="thumb-wrap"><img src="{html.escape(src)}" alt="{html.escape(title)}" loading="lazy"></div>'
            f'<div class="card-body">'
            f'<span class="badge">{html.escape(cat)}</span>'
            f"<h4>{html.escape(title)}</h4>"
            f"<p>{html.escape(desc)}</p>"
            f"</div></article>"
        )

    comparison_blocks: list[str] = []
    for comp_title, rel_a, label_a, rel_b, label_b in COMPARISONS:
        pa, pb = exports / rel_a, exports / rel_b
        if pa.exists() and pb.exists():
            src_a = img_src(pa, out_dir, embed)
            src_b = img_src(pb, out_dir, embed)
            comparison_blocks.append(
                f'<div class="card compare-card">'
                f"<h3>{html.escape(comp_title)}</h3>"
                f'<div class="compare-box" data-compare>'
                f'<img class="compare-base" src="{html.escape(src_b)}" alt="{html.escape(label_b)}">'
                f'<div class="compare-overlay"><img src="{html.escape(src_a)}" alt="{html.escape(label_a)}"></div>'
                f'<div class="compare-divider"></div>'
                f'<span class="compare-label left">{html.escape(label_a)}</span>'
                f'<span class="compare-label right">{html.escape(label_b)}</span>'
                f'<input class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Comparison slider">'
                f"</div></div>"
            )

    table_blocks: list[str] = []
    for label, rel_csv in [
        ("M2 Solver Comparison (RK4 vs. Cash-Karp)", "verify_m2/m2_solver_comparison.csv"),
        ("M4 Acceleration Ablation", "verify_m4/m4_ablation.csv"),
        ("M5 Bloom & Post-Processing Performance", "verify_m5/m5_bloom_perf.csv"),
    ]:
        headers, rows = read_csv_table(exports / rel_csv)
        block = render_table_html(label, headers, rows)
        if block:
            table_blocks.append(block)

    seq_blocks: list[str] = []
    for seq_name, seq_rel in [("Kerr Sequence (M5)", "verify_m5/seq_kerr"), ("Wormhole Sequence (M5)", "verify_m5/seq_wormhole")]:
        seq_dir = exports / seq_rel
        if seq_dir.is_dir():
            frames = sorted(seq_dir.glob("frame_*.png"))
            if frames:
                frame_srcs = [img_src(f, out_dir, embed) for f in frames]
                seq_blocks.append(
                    f'<div class="card seq-card" data-frames=\'{html.escape(json.dumps(frame_srcs))}\'>'
                    f'<div class="seq-head"><h3>{html.escape(seq_name)} ({len(frames)} frames)</h3>'
                    f'<div class="seq-controls">'
                    f'<button type="button" class="btn seq-toggle">Play</button>'
                    f'<span class="seq-counter">1 / {len(frames)}</span>'
                    f"</div></div>"
                    f'<img class="seq-img" src="{html.escape(frame_srcs[0])}" alt="{html.escape(seq_name)}">'
                    f'<input class="seq-range" type="range" min="0" max="{len(frames) - 1}" value="0">'
                    f"</div>"
                )

    gpu_renderer = summary.get("gpu_renderer", "Detected at verification time (run --verify to populate)")
    overall_pass = summary.get("overall_passed")
    status_text = "ALL VERIFIED" if overall_pass is True else ("PARTIAL / SMOKE" if gallery_cards else "NO EXPORTS YET")
    status_cls = "ok" if overall_pass is True else "warn"

    filter_buttons = "".join(
        f'<button type="button" class="filter-btn{" active" if i == 0 else ""}" data-filter="{html.escape(c)}">{html.escape(c)}</button>'
        for i, c in enumerate(categories)
    )

    gallery_html = "".join(gallery_cards) if gallery_cards else (
        '<div class="empty-state">No rendered images found in <code>exports/</code>. '
        "Run <code>./build/relativity_studio --smoke-test</code> or <code>--verify</code> first, "
        "then re-run <code>python3 scripts/generate_html_report.py</code>.</div>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>relativity studio</title>
  <style>
    :root {{
      --bg: #070b14;
      --panel: #0f172a;
      --panel-2: #162033;
      --border: #26344d;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #f59e0b;
      --ok: #22c55e;
      --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #0f1b33 0%, var(--bg) 55%);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      border-bottom: 1px solid var(--border);
      background: rgba(7, 11, 20, 0.85);
      backdrop-filter: blur(10px);
      position: sticky;
      top: 0;
      z-index: 20;
    }}
    .wrap {{ max-width: 1380px; margin: 0 auto; padding: 0 24px; }}
    .topbar {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; padding: 18px 0;
    }}
    .brand h1 {{ margin: 0; font-size: 1.55rem; letter-spacing: 0.04em; text-transform: lowercase; }}
    .brand p {{ margin: 2px 0 0; color: var(--muted); font-size: 0.9rem; }}
    .status-pill {{
      padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;
      border: 1px solid currentColor;
    }}
    .status-pill.ok {{ color: var(--ok); background: rgba(34, 197, 94, 0.12); }}
    .status-pill.warn {{ color: var(--warn); background: rgba(245, 158, 11, 0.12); }}
    main {{ padding: 28px 0 64px; }}
    .stats-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px; margin-bottom: 28px;
    }}
    .card {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 18px;
    }}
    .stat-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }}
    .stat-value {{ margin-top: 6px; font-size: 1.05rem; font-weight: 600; word-break: break-word; }}
    section {{ margin-top: 34px; }}
    .section-head {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; margin-bottom: 16px;
    }}
    .section-head h2 {{ margin: 0; font-size: 1.25rem; }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .filter-btn, .btn {{
      background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
      padding: 6px 13px; border-radius: 8px; cursor: pointer; font-size: 0.85rem;
    }}
    .filter-btn.active, .filter-btn:hover, .btn:hover {{
      border-color: var(--accent); color: var(--accent);
    }}
    .gallery-grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
      gap: 16px;
    }}
    .gallery-card {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      overflow: hidden; cursor: pointer; transition: transform 0.15s ease, border-color 0.15s ease;
    }}
    .gallery-card:hover {{ transform: translateY(-2px); border-color: var(--accent); }}
    .gallery-card.hidden {{ display: none; }}
    .thumb-wrap {{ aspect-ratio: 16 / 9; background: #030712; overflow: hidden; }}
    .thumb-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .card-body {{ padding: 14px 16px; }}
    .badge {{
      display: inline-block; font-size: 0.72rem; font-weight: 700; color: var(--accent);
      background: rgba(56, 189, 248, 0.12); padding: 2px 8px; border-radius: 999px;
    }}
    .card-body h4 {{ margin: 8px 0 4px; font-size: 1rem; }}
    .card-body p {{ margin: 0; color: var(--muted); font-size: 0.85rem; }}
    .compare-grid, .seq-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px;
    }}
    .compare-box {{
      position: relative; aspect-ratio: 16 / 9; overflow: hidden; border-radius: 8px;
      border: 1px solid var(--border); background: #000; user-select: none;
    }}
    .compare-base, .compare-overlay img {{
      position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block;
    }}
    .compare-overlay {{ position: absolute; inset: 0; overflow: hidden; clip-path: inset(0 50% 0 0); }}
    .compare-divider {{
      position: absolute; top: 0; bottom: 0; left: 50%; width: 2px; background: var(--accent);
      box-shadow: 0 0 10px rgba(56, 189, 248, 0.8); pointer-events: none;
    }}
    .compare-label {{
      position: absolute; bottom: 10px; padding: 4px 9px; font-size: 0.76rem; font-weight: 600;
      background: rgba(7, 11, 20, 0.78); border: 1px solid var(--border); border-radius: 6px;
    }}
    .compare-label.left {{ left: 10px; }}
    .compare-label.right {{ right: 10px; }}
    .compare-slider {{
      position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; cursor: ew-resize; margin: 0;
    }}
    .table-card {{ margin-bottom: 18px; }}
    .table-card h3 {{ margin: 0 0 12px; font-size: 1.05rem; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
    th {{ color: var(--accent); font-weight: 600; }}
    .seq-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
    .seq-head h3 {{ margin: 0; font-size: 1.05rem; }}
    .seq-controls {{ display: flex; align-items: center; gap: 10px; }}
    .seq-counter {{ color: var(--muted); font-size: 0.85rem; }}
    .seq-img {{ width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 8px; display: block; }}
    .seq-range {{ width: 100%; margin-top: 10px; }}
    .empty-state {{
      padding: 28px; border: 1px dashed var(--border); border-radius: 12px; color: var(--muted);
    }}
    .lightbox {{
      position: fixed; inset: 0; background: rgba(2, 6, 23, 0.9); display: none;
      align-items: center; justify-content: center; padding: 24px; z-index: 50;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox-inner {{ max-width: 1200px; width: 100%; text-align: center; }}
    .lightbox-inner img {{ max-width: 100%; max-height: 80vh; border-radius: 10px; border: 1px solid var(--border); }}
    .lightbox-meta {{ margin-top: 12px; }}
    .lightbox-meta h3 {{ margin: 0 0 4px; }}
    .lightbox-meta p {{ margin: 0; color: var(--muted); }}
    @media (max-width: 600px) {{
      .compare-grid, .seq-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="wrap topbar">
      <div class="brand">
        <h1>relativity studio</h1>
        <p>GPU-Accelerated Non-Linear Geodesic Ray Tracer &amp; Relativistic Celestial Renderer</p>
      </div>
      <span class="status-pill {status_cls}">{status_text}</span>
    </div>
  </header>

  <main class="wrap">
    <div class="stats-grid">
      <div class="card">
        <div class="stat-label">GPU / Renderer</div>
        <div class="stat-value">{html.escape(str(gpu_renderer))}</div>
      </div>
      <div class="card">
        <div class="stat-label">Exported Visuals</div>
        <div class="stat-value">{len(gallery_cards)} images</div>
      </div>
      <div class="card">
        <div class="stat-label">Benchmark Tables</div>
        <div class="stat-value">{len(table_blocks)} CSV tables</div>
      </div>
      <div class="card">
        <div class="stat-label">Offline Sequences</div>
        <div class="stat-value">{len(seq_blocks)} sequences</div>
      </div>
    </div>

    <section>
      <div class="section-head">
        <h2>Renderings &amp; Diagnostics Gallery</h2>
        <div class="filters">{filter_buttons}</div>
      </div>
      <div class="gallery-grid">{gallery_html}</div>
    </section>

    {"" if not comparison_blocks else f'<section><div class="section-head"><h2>Interactive Before / After Comparisons</h2></div><div class="compare-grid">{"".join(comparison_blocks)}</div></section>'}

    {"" if not seq_blocks else f'<section><div class="section-head"><h2>Offline Keyframed Sequences</h2></div><div class="seq-grid">{"".join(seq_blocks)}</div></section>'}

    {"" if not table_blocks else f'<section><div class="section-head"><h2>Quantitative Verification &amp; Ablation Tables</h2></div>{"".join(table_blocks)}</section>'}
  </main>

  <div class="lightbox" id="lightbox">
    <div class="lightbox-inner">
      <img id="lb-img" src="" alt="">
      <div class="lightbox-meta">
        <h3 id="lb-title"></h3>
        <p id="lb-desc"></p>
      </div>
    </div>
  </div>

  <script>
    document.querySelectorAll('.filter-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const filter = btn.dataset.filter;
        document.querySelectorAll('.gallery-card').forEach(card => {{
          const show = filter === 'All' || card.dataset.category === filter;
          card.classList.toggle('hidden', !show);
        }});
      }});
    }});

    document.querySelectorAll('[data-compare]').forEach(box => {{
      const slider = box.querySelector('.compare-slider');
      const overlay = box.querySelector('.compare-overlay');
      const divider = box.querySelector('.compare-divider');
      const update = () => {{
        const v = slider.value;
        overlay.style.clipPath = `inset(0 ${{100 - v}}% 0 0)`;
        divider.style.left = `${{v}}%`;
      }};
      slider.addEventListener('input', update);
    }});

    const lb = document.getElementById('lightbox');
    const lbImg = document.getElementById('lb-img');
    const lbTitle = document.getElementById('lb-title');
    const lbDesc = document.getElementById('lb-desc');
    document.querySelectorAll('.gallery-card').forEach(card => {{
      card.addEventListener('click', () => {{
        lbImg.src = card.dataset.src;
        lbTitle.textContent = card.dataset.title;
        lbDesc.textContent = card.dataset.desc;
        lb.classList.add('open');
      }});
    }});
    lb.addEventListener('click', () => lb.classList.remove('open'));
    document.addEventListener('keydown', e => {{
      if (e.key === 'Escape') lb.classList.remove('open');
    }});

    document.querySelectorAll('.seq-card').forEach(card => {{
      const frames = JSON.parse(card.dataset.frames || '[]');
      if (!frames.length) return;
      const img = card.querySelector('.seq-img');
      const range = card.querySelector('.seq-range');
      const counter = card.querySelector('.seq-counter');
      const btn = card.querySelector('.seq-toggle');
      let timer = null;
      const setIdx = idx => {{
        range.value = idx;
        img.src = frames[idx];
        counter.textContent = `${{idx + 1}} / ${{frames.length}}`;
      }};
      range.addEventListener('input', () => setIdx(Number(range.value)));
      btn.addEventListener('click', () => {{
        if (timer) {{
          clearInterval(timer);
          timer = null;
          btn.textContent = 'Play';
        }} else {{
          btn.textContent = 'Pause';
          timer = setInterval(() => setIdx((Number(range.value) + 1) % frames.length), 66);
        }}
      }});
    }});
  </script>
</body>
</html>
"""


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate HTML report for Relativity Studio.")
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "exports" / "index.html",
        help="Output HTML file path (default: exports/index.html)",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Embed PNG/SVG assets as base64 data URIs for a single portable HTML file",
    )
    args = parser.parse_args()

    exports = root / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    out_html = args.output if args.output.is_absolute() else (root / args.output)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    html_doc = build_html(exports, out_html, args.embed)
    out_html.write_text(html_doc, encoding="utf-8")
    print(f"[PASS] Generated HTML report: {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
