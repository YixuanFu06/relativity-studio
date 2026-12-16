#!/usr/bin/env python3
"""Automated Desktop evaluation runner for Relativity Studio.

Runs all reproducible benchmark, verification, chart, HTML report, and offline
video sequence deliverables using ONLY the Desktop executable (`relativity_studio`),
while auditing logs and CSVs against past WSLg / power / timing pitfalls.

Usage:
    python3 scripts/run_final_eval.py
    python3 scripts/run_final_eval.py --seq-frames 120 --seq-spp 32
    python3 scripts/run_final_eval.py --skip-build --skip-cpu
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "exports"
BUNDLE = EXPORTS / "final_eval_bundle"
LOGS_DIR = BUNDLE / "logs"


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
    timeout: int | None = None,
    check: bool = True,
) -> tuple[int, str, float]:
    """Run subprocess, tee output to console and optional log file, return (rc, output, elapsed_s)."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    print(f"\n>>> $ {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = -1
        lines.append(f"\n[TIMEOUT] Command exceeded {timeout}s\n")

    elapsed = time.monotonic() - t0
    output = "".join(lines)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")

    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    return rc, output, elapsed


def capture_quiet(cmd: list[str], cwd: Path = ROOT) -> str:
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def find_executable(explicit_exe: Path | None) -> Path:
    if explicit_exe is not None:
        p = explicit_exe if explicit_exe.is_absolute() else (ROOT / explicit_exe)
        if not p.exists():
            raise FileNotFoundError(f"Specified --exe does not exist: {p}")
        return p

    candidates = [
        ROOT / "build" / "relativity_studio",
        ROOT / "build" / "Release" / "relativity_studio.exe",
        ROOT / "build" / "relativity_studio.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Desktop executable not found in build/. Build Release first or omit --skip-build."
    )


def collect_env_info() -> dict[str, Any]:
    git_branch = capture_quiet(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    git_head = capture_quiet(["git", "rev-parse", "--short", "HEAD"])
    git_log = capture_quiet(["git", "log", "-1", "--oneline"])
    git_dirty = capture_quiet(["git", "status", "--porcelain"])

    nvidia_smi = ""
    if shutil.which("nvidia-smi"):
        nvidia_smi = capture_quiet(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,pstate,power.draw,clocks.sm,clocks.mem",
                "--format=csv,noheader",
            ]
        )

    return {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "git_branch": git_branch,
        "git_head": git_head,
        "git_last_commit": git_log,
        "git_dirty": bool(git_dirty),
        "nvidia_smi": nvidia_smi,
        "wsl_distro": os.environ.get("WSL_DISTRO_NAME", ""),
        "display": os.environ.get("DISPLAY", ""),
        "wayland_display": os.environ.get("WAYLAND_DISPLAY", ""),
    }


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_gpu_line(log_text: str) -> tuple[str, str]:
    m = re.search(r"GPU:\s*([^\n]+?)\s*\|\s*DPI Scale:\s*([^\n]+)", log_text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m2 = re.search(r"GPU:\s*([^\n]+)", log_text)
    return (m2.group(1).strip() if m2 else "unknown", "unknown")


def parse_smoke_frame_ms(log_text: str) -> float | None:
    m = re.search(r"1080p dispatch completed in\s*([0-9.]+)\s*ms", log_text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"([0-9.]+)\s*ms", log_text)
    return float(m2.group(1)) if m2 else None


def audit_verify_outputs(verify_log: str) -> dict[str, Any]:
    """Audit Desktop --verify outputs against all known pitfalls and grading criteria."""
    findings: dict[str, Any] = {
        "passes": [],
        "warnings": [],
        "failures": [],
        "bench_resolutions": [],
    }

    gpu_str, dpi_str = parse_gpu_line(verify_log)
    findings["gpu"] = gpu_str
    findings["dpi_scale"] = dpi_str

    lower_gpu = gpu_str.lower()
    if any(sw in lower_gpu for sw in ("llvmpipe", "swiftshader", "softpipe", "microsoft basic")):
        findings["failures"].append(
            f"GPU `--verify` ran on software renderer ({gpu_str}) instead of hardware RTX GPU!"
        )
    else:
        findings["passes"].append(f"Hardware GPU detected: {gpu_str} (DPI Scale: {dpi_str})")

    # Check M1..M5 pass markers
    for m_idx in range(1, 6):
        if f"M{m_idx}=PASS" in verify_log or f"Milestone {m_idx} Verification Complete" in verify_log:
            findings["passes"].append(f"Milestone {m_idx} passed")
        else:
            findings["failures"].append(f"Milestone {m_idx} did NOT report PASS")

    # Resolution audit: catch Round-2 WSLg 2x DPI inflation (e.g. 3840x2160 in M1/M2/M3)
    res_matches = re.findall(r"\[BENCH\][^\n]*?\((\d+x\d+)\)", verify_log)
    findings["bench_resolutions"] = res_matches
    if "3840x2160" in res_matches:
        findings["failures"].append(
            "Detected 3840x2160 in [BENCH] log (possible WSLg 2x DPI scale inflation)!"
        )
    else:
        findings["passes"].append("Resolution audit clean: no 3840x2160 DPI inflation detected")

    # M2 solver CSV monotonicity & PSNR audit
    m2_rows = {r["Solver"]: r for r in read_csv_dicts(EXPORTS / "verify_m2" / "m2_solver_comparison.csv")}
    if m2_rows:
        ck_loose = m2_rows.get("CashKarp_tol2e-4")
        ck_tight = m2_rows.get("CashKarp_tol3e-5")
        if ck_loose and ck_tight:
            loose_steps = float(ck_loose["AvgSteps"])
            tight_steps = float(ck_tight["AvgSteps"])
            loose_ms = float(ck_loose["KernelMs"])
            tight_ms = float(ck_tight["KernelMs"])
            if tight_steps > loose_steps and tight_ms + 0.05 < loose_ms:
                findings["warnings"].append(
                    f"M2 KernelMs inverted ({ck_loose['Solver']} {loose_ms:.3f}ms vs "
                    f"{ck_tight['Solver']} {tight_ms:.3f}ms despite fewer steps {loose_steps:.1f} vs {tight_steps:.1f}); "
                    "check GPU boost clock / thermal / driver power state."
                )
            else:
                findings["passes"].append(
                    f"M2 solver timing monotonic ({loose_ms:.2f} ms @ {loose_steps:.1f} steps -> "
                    f"{tight_ms:.2f} ms @ {tight_steps:.1f} steps)"
                )
        for name, row in m2_rows.items():
            psnr = float(row["PSNR_dB"])
            if psnr < 35.0:
                findings["warnings"].append(f"M2 {name} PSNR unusually low: {psnr:.2f} dB")
    else:
        findings["failures"].append("Missing exports/verify_m2/m2_solver_comparison.csv")

    # M4 4-stage 1080p ablation audit
    m4_rows = [
        r for r in read_csv_dicts(EXPORTS / "verify_m4" / "m4_ablation.csv")
        if r.get("Resolution") == "1920x1080"
    ]
    if len(m4_rows) >= 4:
        s3 = m4_rows[3]
        speedup = float(s3["SpeedupVsBaseline"])
        fps_1080 = float(s3["ViewportFPS"])
        psnr_1080 = float(s3["PSNR_vs_Stage1"])
        findings["passes"].append(
            f"M4 1080p Stage 3: Kernel={float(s3['KernelMs']):.2f}ms, "
            f"Viewport={fps_1080:.2f} FPS, Speedup={speedup:.2f}x, PSNR={psnr_1080:.2f} dB"
        )
        if psnr_1080 < 40.0:
            findings["failures"].append(f"M4 Stage 3 lossless PSNR {psnr_1080:.2f} dB < 40 dB")
        elif psnr_1080 < 45.0:
            findings["warnings"].append(f"M4 Stage 3 lossless PSNR {psnr_1080:.2f} dB (passed >=40 dB gate, below 45 dB target)")
    else:
        findings["failures"].append("Missing or incomplete 1920x1080 rows in m4_ablation.csv")

    # M5 Bloom 1080p perf audit
    m5_rows = read_csv_dicts(EXPORTS / "verify_m5" / "m5_bloom_perf.csv")
    bloom_1080_on = [
        r for r in m5_rows if r.get("Resolution") == "1920x1080" and r.get("BloomEnabled") == "1"
    ]
    if bloom_1080_on:
        row = bloom_1080_on[0]
        b_ms = float(row["BloomMs"])
        v_fps = float(row["ViewportFPS"])
        findings["passes"].append(
            f"M5 1080p Bloom=ON: Bloom={b_ms:.2f} ms, Viewport={v_fps:.2f} FPS"
        )
        if b_ms >= 15.0:
            findings["failures"].append(f"M5 1080p BloomMs {b_ms:.2f} ms >= 15 ms")
    else:
        findings["failures"].append("Missing 1920x1080 BloomEnabled=1 row in m5_bloom_perf.csv")

    return findings


def verify_required_files(skip_sequences: bool, ffmpeg_ran: bool) -> list[str]:
    missing: list[str] = []
    required = [
        EXPORTS / "smoke_test.png",
        EXPORTS / "smoke_test.hdr",
        EXPORTS / "verify_m1" / "m1_linear_clamped.png",
        EXPORTS / "verify_m1" / "m1_aces_filmic.png",
        EXPORTS / "verify_m1" / "m1_64spp.png",
        EXPORTS / "verify_m2" / "m2_schwarzschild_beauty.png",
        EXPORTS / "verify_m2" / "m2_wormhole_beauty.png",
        EXPORTS / "verify_m2" / "m2_solver_comparison.csv",
        EXPORTS / "verify_m3" / "m3_kerr_a099_beauty.png",
        EXPORTS / "verify_m3" / "m3_kerr_a099_gfactor.png",
        EXPORTS / "verify_m3" / "m3_aberration_beta09.png",
        EXPORTS / "verify_m3" / "m3_kerr_invariants.csv",
        EXPORTS / "verify_m4" / "m4_kerr_vol_beauty.png",
        EXPORTS / "verify_m4" / "m4_ablation_heatmap_stage1.png",
        EXPORTS / "verify_m4" / "m4_ablation_heatmap_stage3.png",
        EXPORTS / "verify_m4" / "m4_ablation.csv",
        EXPORTS / "verify_m5" / "m5_bloom_triptych.png",
        EXPORTS / "verify_m5" / "m5_aces_bloom.png",
        EXPORTS / "verify_m5" / "m5_bloom_perf.csv",
        EXPORTS / "verify_m5" / "m5_sequence_contact_sheet.png",
        EXPORTS / "verify_all" / "fig1_solver_ablation.png",
        EXPORTS / "verify_all" / "fig1_solver_ablation.svg",
        EXPORTS / "verify_all" / "fig2_accel_ablation_1080p.png",
        EXPORTS / "verify_all" / "fig2_accel_ablation_1080p.svg",
        EXPORTS / "verify_all" / "fig3_metrics_showcase_collage.png",
        EXPORTS / "verify_all" / "fig4_diagnostics_collage.png",
        EXPORTS / "index.html",
    ]
    if not skip_sequences:
        required.extend(
            [
                EXPORTS / "showcase_kerr_1080p.png",
                EXPORTS / "showcase_kerr_1080p.hdr",
                EXPORTS / "seq_kerr" / "frame_0000.png",
                EXPORTS / "seq_wormhole" / "frame_0000.png",
            ]
        )
        if ffmpeg_ran:
            required.extend([EXPORTS / "demo_kerr.mp4", EXPORTS / "demo_wormhole.mp4"])

    for p in required:
        if not p.exists() or p.stat().st_size < 128:
            missing.append(str(p.relative_to(ROOT)))
    return missing


def build_desktop_and_cuda(skip_build: bool, exe_override: Path | None) -> tuple[Path, str]:
    cuda_status = "skipped"
    if not skip_build:
        build_dir = ROOT / "build"
        cmake_cfg = ["cmake", "-S", str(ROOT), "-B", str(build_dir)]
        if os.name != "nt":
            cmake_cfg.append("-DCMAKE_BUILD_TYPE=Release")
        run_cmd(cmake_cfg, log_path=LOGS_DIR / "cmake_configure.log")
        run_cmd(
            ["cmake", "--build", str(build_dir), "--config", "Release", "--parallel"],
            log_path=LOGS_DIR / "cmake_build.log",
        )

        cuda_script = ROOT / "scripts" / "build_cuda.sh"
        if os.name != "nt" and shutil.which("nvcc") and cuda_script.exists():
            rc, _, _ = run_cmd(
                ["bash", str(cuda_script)],
                log_path=LOGS_DIR / "cuda_build.log",
                check=False,
            )
            cuda_status = "PASS (librelativity_cuda.so compiled)" if rc == 0 else f"WARN (rc={rc})"
        elif os.name != "nt":
            cuda_status = "not-run (nvcc not found)"

    exe = find_executable(exe_override)
    return exe, cuda_status


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated Desktop final evaluation for Relativity Studio.")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing build/ binary")
    parser.add_argument("--skip-cpu", action="store_true", help="Skip Linux LIBGL_ALWAYS_SOFTWARE=1 smoke test")
    parser.add_argument("--skip-sequences", action="store_true", help="Skip offline 720p sequences & MP4 encode")
    parser.add_argument("--seq-frames", type=int, default=90, help="Frames per offline sequence (default: 90)")
    parser.add_argument("--seq-spp", type=int, default=16, help="SPP per frame for offline sequences (default: 16)")
    parser.add_argument("--seq-width", type=int, default=1280, help="Offline sequence width (default: 1280)")
    parser.add_argument("--seq-height", type=int, default=720, help="Offline sequence height (default: 720)")
    parser.add_argument("--exe", type=Path, default=None, help="Explicit path to Desktop executable")
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    env_info = collect_env_info()
    (BUNDLE / "env_info.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("=== Relativity Studio Automated Desktop Evaluation ===")
    print(f"Git: {env_info['git_branch']} @ {env_info['git_head']} ({env_info['git_last_commit']})")
    if env_info["nvidia_smi"]:
        print(f"nvidia-smi: {env_info['nvidia_smi']}")

    exe, cuda_status = build_desktop_and_cuda(args.skip_build, args.exe)
    print(f"Using Desktop executable: {exe}")

    # 1. Optional CPU software baseline smoke test on Linux/WSL
    cpu_ms: float | None = None
    cpu_note = "skipped"
    if not args.skip_cpu and sys.platform.startswith("linux"):
        rc, cpu_out, _ = run_cmd(
            [str(exe), "--smoke-test"],
            env={"LIBGL_ALWAYS_SOFTWARE": "1"},
            log_path=LOGS_DIR / "smoke_cpu.log",
            timeout=180,
            check=False,
        )
        if rc == 0:
            cpu_ms = parse_smoke_frame_ms(cpu_out)
            cpu_note = f"PASS ({cpu_ms:.2f} ms)" if cpu_ms is not None else "PASS"
        else:
            cpu_note = f"WARN (rc={rc}; Mesa llvmpipe unavailable or timed out)"

    # 2. Hardware GPU smoke test
    _, gpu_smoke_out, _ = run_cmd([str(exe), "--smoke-test"], log_path=LOGS_DIR / "smoke_gpu.log")
    gpu_ms = parse_smoke_frame_ms(gpu_smoke_out)
    gpu_smoke_info, _ = parse_gpu_line(gpu_smoke_out)
    if gpu_ms is not None and gpu_ms > 30.0:
        print(
            f"[WARN] GPU --smoke-test took {gpu_ms:.2f} ms (> 30 ms). "
            "Check AC power, High Performance mode, and GPU boost clocks!"
        )

    # 3. Full M1-M5 verification
    _, verify_out, verify_elapsed = run_cmd(
        [str(exe), "--verify"],
        log_path=LOGS_DIR / "verify.log",
    )
    audit = audit_verify_outputs(verify_out)

    # 4. Report figures & embedded HTML showcase
    run_cmd([sys.executable, str(ROOT / "scripts" / "generate_report_figures.py")], log_path=LOGS_DIR / "figures.log")
    run_cmd(
        [sys.executable, str(ROOT / "scripts" / "generate_html_report.py"), "--embed"],
        log_path=LOGS_DIR / "html_report.log",
    )

    # 5. Offline 720p sequences + 1080p showcase PNG/HDR + ffmpeg MP4
    ffmpeg_ran = False
    if not args.skip_sequences:
        run_cmd(
            [
                str(exe),
                "--export-sequences",
                "--seq-preset",
                "all",
                "--seq-frames",
                str(args.seq_frames),
                "--seq-spp",
                str(args.seq_spp),
                "--seq-width",
                str(args.seq_width),
                "--seq-height",
                str(args.seq_height),
            ],
            log_path=LOGS_DIR / "sequences.log",
        )
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            for name, out_mp4 in (("seq_kerr", "demo_kerr.mp4"), ("seq_wormhole", "demo_wormhole.mp4")):
                seq_dir = EXPORTS / name
                run_cmd(
                    [
                        ffmpeg,
                        "-y",
                        "-framerate",
                        "30",
                        "-i",
                        str(seq_dir / "frame_%04d.png"),
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-crf",
                        "18",
                        str(EXPORTS / out_mp4),
                    ],
                    log_path=LOGS_DIR / f"ffmpeg_{name}.log",
                )
            ffmpeg_ran = True
        else:
            audit["warnings"].append("ffmpeg not found; PNG sequences exported but demo_kerr.mp4/demo_wormhole.mp4 not encoded.")

    missing_files = verify_required_files(args.skip_sequences, ffmpeg_ran)
    if missing_files:
        audit["failures"].append(f"Missing required deliverables: {', '.join(missing_files)}")

    # Write structured summary markdown
    speedup_str = (
        f"{cpu_ms / gpu_ms:.1f}x ({cpu_ms:.2f} ms CPU -> {gpu_ms:.2f} ms GPU)"
        if (cpu_ms and gpu_ms and gpu_ms > 0)
        else f"GPU={gpu_ms:.2f} ms" if gpu_ms else "n/a"
    )
    summary_lines = [
        "# Relativity Studio Automated Desktop Evaluation Summary",
        "",
        f"- **Timestamp (UTC):** `{env_info['timestamp']}`",
        f"- **Git:** `{env_info['git_branch']}` @ `{env_info['git_head']}` (`{env_info['git_last_commit']}`)",
        f"- **Executable (Desktop):** `{exe}`",
        f"- **GPU (`--verify`):** `{audit.get('gpu', 'unknown')}` | **DPI Scale:** `{audit.get('dpi_scale', 'unknown')}`",
        f"- **Smoke Test (`--smoke-test`):** {speedup_str} | CPU baseline: {cpu_note}",
        f"- **CUDA Build Check (`build_cuda.sh`):** {cuda_status}",
        f"- **Full Verification Runtime:** {verify_elapsed:.2f} s",
        "",
        "## Automated Audit Checks",
        "",
        "### Passes",
        *[f"- [PASS] {p}" for p in audit["passes"]],
        "",
        "### Warnings",
        *(["- None"] if not audit["warnings"] else [f"- [WARN] {w}" for w in audit["warnings"]]),
        "",
        "### Failures",
        *(["- None"] if not audit["failures"] else [f"- [FAIL] {f}" for f in audit["failures"]]),
        "",
        "## Remaining Manual Step",
        "- Record a live 1920x1080 @ >=30 FPS interactive Desktop session (`exports/interactive_demo.mp4`) "
        "showing mouse orbit/6-DOF flight, live Mass/Spin/Disk controls, and diagnostic toggles (`Step Heatmap`, `g-Factor`).",
        "",
    ]
    summary_path = BUNDLE / "EVAL_SUMMARY.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    # Also copy CSVs & report figures into bundle for quick sharing
    bundle_data = BUNDLE / "data"
    bundle_figs = BUNDLE / "figures"
    bundle_data.mkdir(parents=True, exist_ok=True)
    bundle_figs.mkdir(parents=True, exist_ok=True)
    for csv_file in [
        EXPORTS / "verify_m2" / "m2_solver_comparison.csv",
        EXPORTS / "verify_m3" / "m3_kerr_invariants.csv",
        EXPORTS / "verify_m4" / "m4_ablation.csv",
        EXPORTS / "verify_m5" / "m5_bloom_perf.csv",
    ]:
        if csv_file.exists():
            shutil.copy2(csv_file, bundle_data / csv_file.name)
    for fig_file in (EXPORTS / "verify_all").glob("*"):
        if fig_file.is_file():
            shutil.copy2(fig_file, bundle_figs / fig_file.name)

    print(f"\n=== Evaluation Complete ===")
    print(f"Summary written to: {summary_path}")
    print(f"Passes: {len(audit['passes'])}, Warnings: {len(audit['warnings'])}, Failures: {len(audit['failures'])}")
    if audit["failures"]:
        for f in audit["failures"]:
            print(f"  [FAIL] {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
