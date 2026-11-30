"""livestream the cameras to a port"""

import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

PORT = 8001
QUALITY = 80
PAGE = b"<body style='margin:0;background:#111'><img src='/stream' style='width:100%'>"


def tailscale_ip():
    try:
        out = subprocess.run(
            ["tailscale", "ip", "-4"], capture_output=True, text=True, check=True
        )
        return out.stdout.split()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "127.0.0.1"


class Stream:
    def __init__(self, port=PORT):
        self.jpeg = b""
        self.version = 0
        self.cond = threading.Condition()
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
                    self.end_headers()
                    seen = [-1]
                    try:
                        while True:
                            with stream.cond:
                                stream.cond.wait_for(lambda: stream.version != seen[0])
                                seen[0], jpeg = stream.version, stream.jpeg
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                                + jpeg + b"\r\n"
                            )
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(PAGE)

            def log_message(self, format, *args):
                pass

        self.host = tailscale_ip()
        self.server = ThreadingHTTPServer((self.host, port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"streaming at http://{self.host}:{port}")

    def publish(self, images):
        """images: {camera: (H, W, 3) rgb uint8}, shown side by side"""
        frame = np.concatenate(list(images.values()), 1)
        ok, buf = cv2.imencode(
            ".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, QUALITY]
        )
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.version += 1
                self.cond.notify_all()


if __name__ == "__main__":
    import time
    from pathlib import Path

    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    from tools import data, robot

    cams = {}
    for name, path in robot.CAMERA_PATHS.items():
        cams[name] = OpenCVCamera(OpenCVCameraConfig(
            index_or_path=Path(path), fps=data.FPS, width=640, height=480,
            fourcc="MJPG",
        ))
        cams[name].connect()
    stream = Stream()
    try:
        while True:
            stream.publish({n: c.read_latest() for n, c in cams.items()})
            time.sleep(1 / data.FPS)
    finally:
        for c in cams.values():
            c.disconnect()
