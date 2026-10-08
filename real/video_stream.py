"""MJPEG-over-HTTP video stream of the annotated frames, for real.visual_servo's
remote mode (watched with real.ground_station or any browser).

    http://<robot-ip>:<port>/stream.mjpg   (also served at /)

publish() only keeps a reference copy of the newest frame; a background
thread JPEG-encodes it, and only while someone is watching, so the control
loop never waits on encoding or on a slow client. Each client always gets the
newest encoded frame: a client that falls behind skips frames instead of
building up delay.

Standard library + OpenCV only (no Flask needed on the robot computer).
"""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

BOUNDARY = b"frame"


class MjpegServer:
    def __init__(self, port, quality=70, max_width=960, host="0.0.0.0"):
        self.quality = quality
        self.max_width = max_width
        self._cond = threading.Condition()
        self._frame, self._frame_id = None, 0   # newest published frame (raw)
        self._jpeg, self._jpeg_id = None, 0     # newest encoded frame, same id as its raw frame
        self._clients = 0
        self._closed = False

        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in ("/", "/stream.mjpg"):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.end_headers()
                server._serve(self.wfile)

            def log_message(self, fmt, *args):
                pass  # no per-request lines in the servo log

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self._encode_loop, daemon=True).start()

    def publish(self, frame):
        """Offer the newest frame (BGR). Cheap: a copy only while a client is connected."""
        with self._cond:
            if self._clients == 0 or self._closed:
                return
            self._frame = frame.copy()
            self._frame_id += 1
            self._cond.notify_all()

    def _encode_loop(self):
        done = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._closed or self._frame_id != done)
                if self._closed:
                    return
                frame, done = self._frame, self._frame_id
            h, w = frame.shape[:2]
            if w > self.max_width:
                frame = cv2.resize(frame, (self.max_width, round(h * self.max_width / w)),
                                   interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                with self._cond:
                    self._jpeg, self._jpeg_id = buf.tobytes(), done
                    self._cond.notify_all()

    def _serve(self, wfile):
        with self._cond:
            self._clients += 1
        sent = 0
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._closed or self._jpeg_id != sent, timeout=1.0)
                    if self._closed:
                        return
                    if self._jpeg_id == sent:
                        continue
                    jpeg, sent = self._jpeg, self._jpeg_id
                wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass  # client went away
        finally:
            with self._cond:
                self._clients -= 1

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._httpd.shutdown()
        self._httpd.server_close()
