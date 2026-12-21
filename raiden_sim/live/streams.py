"""Live MJPEG streams of the station's cameras, for the floating camera window.

A small HTTP server (``/stream/<camera>?w=<width>``) in the station process: the
station page's floating window shows these as plain ``<img>`` streams, which
browsers play natively. The right wrist camera is turned upright, as policies
and the converter see it. Streams follow the station across task switches.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlparse

import cv2


class CameraStreams:
    def __init__(
        self,
        backend: Callable[[], object],
        host: str = "127.0.0.1",
        port: int = 8091,
        *,
        fps: float = 15.0,
    ):
        self._backend, self.fps = backend, fps
        self._stop = threading.Event()
        streams = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def do_GET(self):
                url = urlparse(self.path)
                if not url.path.startswith("/stream/"):
                    self.send_error(404)
                    return
                width = int(parse_qs(url.query).get("w", ["480"])[0])
                streams._stream(self, url.path[len("/stream/") :], width)

        self._server = None
        for candidate in range(port, port + 10):  # the next free port, as viser does
            try:
                self._server = ThreadingHTTPServer((host, candidate), Handler)
                break
            except OSError:
                continue
        if self._server is None:
            raise OSError(f"no free port for the camera streams in {port}-{port + 9}")
        self._server.daemon_threads = True
        self.url = f"http://{host}:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _stream(self, handler, name: str, width: int) -> None:
        handler.send_response(200)
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        handler.end_headers()
        renderer, last, period = None, 0, 1.0 / self.fps
        try:
            while not self._stop.is_set():
                b = self._backend()
                if b is None or name not in b.world.cameras:
                    time.sleep(0.2)  # a task is loading
                    continue
                if b.renderer is not renderer:  # a new world counts its frames from 1
                    renderer, last = b.renderer, 0
                t0 = time.monotonic()
                frame = renderer.wait_frame(name, last, timeout=1.0)
                if frame is None:
                    continue
                last = frame.seq
                img = frame.color_bgr
                h, w = img.shape[:2]
                if 0 < width < w:
                    img = cv2.resize(
                        img, (width, width * h // w), interpolation=cv2.INTER_AREA
                    )
                if name == "right_wrist_camera":
                    img = img[::-1, ::-1]
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue
                handler.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode()
                    + b"\r\n\r\n"
                    + jpg.tobytes()
                    + b"\r\n"
                )
                handler.wfile.flush()
                spare = period - (time.monotonic() - t0)
                if spare > 0:
                    time.sleep(spare)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed or reloaded

    def close(self) -> None:
        self._stop.set()
        self._server.shutdown()
        self._server.server_close()


#: Where the floating window sits on the page.
CORNERS = {
    "bottom left": "left:16px; bottom:16px",
    "bottom right": "right:16px; bottom:16px",
    "top left": "left:16px; top:16px",
}


def overlay_html(
    url: str, cameras: list[str], *, width: int, corner: str, stream_width: int
) -> str:
    """The floating window: a grid of the cameras' streams, resizable from its corner."""
    figures = "".join(
        '<figure style="margin:0;position:relative;background:#000;border-radius:4px;overflow:hidden">'
        f'<img src="{url}/stream/{name}?w={stream_width}" style="width:100%;display:block">'
        '<figcaption style="position:absolute;left:6px;top:4px;color:#fff;'
        'font:11px ui-monospace,Menlo,monospace;background:rgba(0,0,0,.55);padding:0 5px;border-radius:3px">'
        f"{name.replace('_camera', '').replace('_', ' ')}</figcaption></figure>"
        for name in cameras
    )
    return (
        f'<div style="position:fixed;{CORNERS[corner]};z-index:20;width:{width}px;'
        "min-width:240px;resize:horizontal;overflow:hidden;display:grid;"
        "grid-template-columns:1fr 1fr;gap:4px;padding:5px;border-radius:8px;"
        'background:rgba(15,16,19,.9);box-shadow:0 6px 20px rgba(0,0,0,.35)">'
        f"{figures}</div>"
    )
