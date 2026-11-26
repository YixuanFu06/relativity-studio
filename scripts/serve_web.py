#!/usr/bin/env python3
"""Local HTTP server for Relativity Studio WebGL2 viewer with live FPS telemetry monitor."""

from __future__ import annotations

import argparse
import functools
import json
import sys
import threading
import time
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class TelemetryState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.last_report_ts = 0.0
        self.samples = 0
        self.min_fps = float("inf")
        self.max_fps = 0.0
        self.sum_fps = 0.0
        self.latest: dict[str, Any] = {}

    def update(self, payload: dict[str, Any]) -> None:
        fps = float(payload.get("fps", 0.0))
        frame_ms = float(payload.get("frameMs", 0.0))
        w = int(payload.get("width", 0))
        h = int(payload.get("height", 0))
        dist = float(payload.get("dist", 0.0))
        scale = float(payload.get("scale", 1.0))
        renderer = str(payload.get("renderer", "Unknown WebGL2"))

        with self.lock:
            self.last_report_ts = time.time()
            self.samples += 1
            if fps > 0.0:
                self.min_fps = min(self.min_fps, fps)
                self.max_fps = max(self.max_fps, fps)
                self.sum_fps += fps
            avg_fps = self.sum_fps / self.samples if self.samples > 0 else 0.0
            self.latest = payload

        now_str = datetime.now().strftime("%H:%M:%S")
        tag = "[LOW FPS]" if fps < 30.0 else "[FPS OK ]"
        min_disp = self.min_fps if self.min_fps < float("inf") else 0.0
        print(
            f"[{now_str}] {tag} {fps:5.1f} FPS ({frame_ms:5.1f} ms) | "
            f"avg {avg_fps:5.1f} min {min_disp:5.1f} max {self.max_fps:5.1f} | "
            f"res {w}x{h} ({scale:.2f}x) | dist {dist:.2f}M | {renderer}",
            flush=True,
        )


def make_handler(web_dir: Path, state: TelemetryState):
    class RelativityHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(web_dir), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy static asset logs so FPS telemetry stays readable
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                with state.lock:
                    body = json.dumps(
                        {
                            "status": "ok",
                            "samples": state.samples,
                            "latest": state.latest,
                        }
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def do_POST(self) -> None:
            if self.path != "/telemetry":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 8192))
            try:
                payload = json.loads(raw.decode("utf-8"))
                if isinstance(payload, dict):
                    state.update(payload)
            except Exception:
                self.send_error(400, "Invalid telemetry JSON")
                return
            self.send_response(204)
            self.end_headers()

    return RelativityHandler


def watchdog_loop(state: TelemetryState, url: str) -> None:
    while True:
        time.sleep(10.0)
        with state.lock:
            idle = time.time() - state.last_report_ts
            samples = state.samples
        now_str = datetime.now().strftime("%H:%M:%S")
        if samples == 0:
            print(f"[{now_str}] [WAIT] Open {url} in your browser to stream live FPS telemetry...", flush=True)
        elif idle > 8.0:
            print(f"[{now_str}] [IDLE] No FPS report for {idle:.0f}s (tab backgrounded or closed).", flush=True)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Serve Relativity Studio WebGL2 viewer and monitor FPS.")
    parser.add_argument("--bind", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port (default: 8080)")
    args = parser.parse_args()

    web_dir = root / "web"
    if not (web_dir / "index.html").is_file():
        print(f"Error: {web_dir / 'index.html'} not found.", file=sys.stderr)
        return 1

    state = TelemetryState()
    url = f"http://{args.bind}:{args.port}/"
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(web_dir, state))

    t = threading.Thread(target=watchdog_loop, args=(state, url), daemon=True)
    t.start()

    print(f"Relativity Studio WebGL2 server listening at {url}", flush=True)
    print("Monitoring live browser FPS telemetry (Ctrl+C to stop)...", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
