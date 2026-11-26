#!/usr/bin/env python3
"""Local HTTP server for Relativity Studio with WebGL2 telemetry & optional CUDA backend."""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import threading
import time
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class CudaRenderer:
    """Thin ctypes wrapper around build/librelativity_cuda.so."""

    def __init__(self, lib_path: Path) -> None:
        self.available = False
        self.device_name = ""
        self._lib: ctypes.CDLL | None = None
        self._lock = threading.Lock()
        self._host_buf: ctypes.Array[ctypes.c_ubyte] | None = None
        self._host_cap = 0

        if not lib_path.is_file():
            return

        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.rs_cuda_available.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.rs_cuda_available.restype = ctypes.c_int
            lib.rs_cuda_render.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_ubyte),
            ]
            lib.rs_cuda_render.restype = ctypes.c_int
            lib.rs_cuda_cleanup.argtypes = []
            lib.rs_cuda_cleanup.restype = None

            name_buf = ctypes.create_string_buffer(256)
            if lib.rs_cuda_available(name_buf, 256) == 1:
                self._lib = lib
                self.available = True
                self.device_name = name_buf.value.decode("utf-8", errors="replace")
        except Exception as exc:
            print(f"[CUDA] Failed to load {lib_path}: {exc}", file=sys.stderr, flush=True)

    def render(self, width: int, height: int, params: list[float]) -> tuple[bytes, float]:
        if not self.available or self._lib is None:
            raise RuntimeError("CUDA backend is not available")
        width = max(64, min(width, 3840))
        height = max(64, min(height, 2160))
        needed = width * height * 4
        arr_t = ctypes.c_float * 28
        c_params = arr_t(*params[:28])

        with self._lock:
            if needed > self._host_cap or self._host_buf is None:
                self._host_buf = (ctypes.c_ubyte * needed)()
                self._host_cap = needed
            t0 = time.perf_counter()
            rc = self._lib.rs_cuda_render(width, height, c_params, self._host_buf)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if rc != 0:
                raise RuntimeError(f"rs_cuda_render failed with code {rc}")
            return bytes(memoryview(self._host_buf)[:needed]), elapsed_ms

    def cleanup(self) -> None:
        if self._lib is not None:
            with self._lock:
                self._lib.rs_cuda_cleanup()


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
        renderer = str(payload.get("renderer", "Unknown"))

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


def make_handler(web_dir: Path, state: TelemetryState, cuda: CudaRenderer):
    class RelativityHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(web_dir), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                with state.lock:
                    body = json.dumps(
                        {
                            "status": "ok",
                            "cudaAvailable": cuda.available,
                            "cudaDevice": cuda.device_name,
                            "samples": state.samples,
                            "latest": state.latest,
                        }
                    ).encode("utf-8")
                self._send_json(200, body)
                return
            if path == "/cuda/info":
                body = json.dumps(
                    {"available": cuda.available, "device": cuda.device_name}
                ).encode("utf-8")
                self._send_json(200, body)
                return
            super().do_GET()

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 16384))
            try:
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON object expected")
            except Exception:
                self.send_error(400, "Invalid JSON")
                return

            if path == "/telemetry":
                state.update(payload)
                self.send_response(204)
                self.end_headers()
                return

            if path == "/cuda/render":
                if not cuda.available:
                    self._send_json(503, json.dumps({"error": "CUDA library not available"}).encode("utf-8"))
                    return
                try:
                    w = int(payload.get("width", 960))
                    h = int(payload.get("height", 540))
                    params = [float(x) for x in payload.get("params", [])]
                    if len(params) < 28:
                        raise ValueError("Expected 28 float params")
                    rgba, render_ms = cuda.render(w, h, params)
                except Exception as exc:
                    self._send_json(500, json.dumps({"error": str(exc)}).encode("utf-8"))
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(rgba)))
                self.send_header("X-Render-Ms", f"{render_ms:.3f}")
                self.send_header("X-Width", str(w))
                self.send_header("X-Height", str(h))
                self.end_headers()
                self.wfile.write(rgba)
                return

            self.send_error(404)

        def _send_json(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return RelativityHandler


def watchdog_loop(state: TelemetryState, url: str) -> None:
    while True:
        time.sleep(10.0)
        with state.lock:
            idle = time.time() - state.last_report_ts
            samples = state.samples
        now_str = datetime.now().strftime("%H:%M:%S")
        if samples == 0:
            print(
                f"[{now_str}] [WAIT] Open {url} (or {url}?backend=cuda) to stream live FPS...",
                flush=True,
            )
        elif idle > 8.0:
            print(f"[{now_str}] [IDLE] No FPS report for {idle:.0f}s (tab backgrounded or closed).", flush=True)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Serve Relativity Studio WebGL2/CUDA viewer and monitor FPS.")
    parser.add_argument("--bind", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port (default: 8080)")
    args = parser.parse_args()

    web_dir = root / "web"
    if not (web_dir / "index.html").is_file():
        print(f"Error: {web_dir / 'index.html'} not found.", file=sys.stderr)
        return 1

    cuda = CudaRenderer(root / "build" / "librelativity_cuda.so")
    if cuda.available:
        print(f"[CUDA] Ready: {cuda.device_name}", flush=True)
    else:
        print("[CUDA] Unavailable (build/librelativity_cuda.so not found or no CUDA device); WebGL2 only.", flush=True)

    state = TelemetryState()
    url = f"http://{args.bind}:{args.port}/"
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(web_dir, state, cuda))

    t = threading.Thread(target=watchdog_loop, args=(state, url), daemon=True)
    t.start()

    print(f"Relativity Studio server listening at {url}", flush=True)
    print(f"  WebGL2 mode : {url}", flush=True)
    print(f"  CUDA mode   : {url}?backend=cuda", flush=True)
    print("Monitoring live browser FPS telemetry (Ctrl+C to stop)...", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.", flush=True)
    finally:
        cuda.cleanup()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
