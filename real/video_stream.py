"""Video outputs for real.visual_servo's annotated frames.

MjpegServer: MJPEG over HTTP, watched with real.ground_station or any browser
(over WiFi, or for debugging):

    http://<robot-ip>:<port>/stream.mjpg   (also served at /)

RawFrameServer: raw frames over local TCP for tools/hdmi_out.sh, which shows
them on the HDMI/DP output (e.g. into a Herelink air unit) through GStreamer
and DRM -- no JPEG, no desktop, scaling in hardware.

H264UdpStreamer: H.264 in MPEG-TS over UDP to the ground station, encoded by an
ffmpeg process (libx264): a fraction of MJPEG's bit rate for the same picture,
and no TCP retransmission stalls over a radio link. Watched with
real.ground_station --video udp://0.0.0.0:<port>.

Mp4Recorder: the frames into a local MP4 file (H.264 through PyAV, which LeRobot
installs; OpenCV's MPEG-4 Part 2 without it), timed by the wall clock.

publish() only keeps a reference copy of the newest frame, and only while
someone is connected; background threads encode and send it, so the control
loop never waits on encoding or on a slow client. Each client always gets the
newest frame: a client that falls behind skips frames instead of building up
delay.

Standard library + OpenCV only (no Flask needed on the robot computer); the
H.264 stream needs the ffmpeg program.
"""

import fractions
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

BOUNDARY = b"frame"


class MjpegServer:
    def __init__(self, port, quality=70, max_width=960, max_fps=None, host="0.0.0.0"):
        """max_fps: publish() takes at most this many frames a second (None: all);
        with quality and max_width, it sets the stream's bit rate and encoding cost."""
        self.quality = quality
        self.max_width = max_width
        self._min_dt = 1.0 / max_fps if max_fps else 0.0
        self._t_next = 0.0                       # publish() takes no frame before this (monotonic)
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
        """Offer the newest frame (BGR). Cheap: a copy only while a client is connected,
        and at most max_fps a second."""
        now = time.monotonic()
        with self._cond:
            if self._clients == 0 or self._closed or now < self._t_next:
                return
            self._t_next = max(self._t_next, now - self._min_dt) + self._min_dt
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


class RawFrameServer:
    """Raw BGRx frames (width * height * 4 bytes each, back to back, no header)
    to every client of a TCP port, by default on localhost only. The reader must
    know the frame size: real.visual_servo's is so101.camera_config.COLOR_MODE.
    """

    def __init__(self, port, host="127.0.0.1"):
        self._cond = threading.Condition()
        self._frame, self._frame_id = None, 0   # newest published frame (BGR)
        self._clients = 0
        self._closed = False
        self._sock = socket.create_server((host, port))
        self.port = self._sock.getsockname()[1]
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def publish(self, frame):
        """Offer the newest frame (BGR). Cheap: a copy only while a client is connected."""
        with self._cond:
            if self._clients == 0 or self._closed:
                return
            self._frame = frame.copy()
            self._frame_id += 1
            self._cond.notify_all()

    def _accept_loop(self):
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return  # closed
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        with self._cond:
            self._clients += 1
        sent = 0
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._closed or self._frame_id != sent, timeout=1.0)
                    if self._closed:
                        return
                    if self._frame_id == sent:
                        continue
                    frame, sent = self._frame, self._frame_id
                conn.sendall(cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA))
        except OSError:
            pass  # client went away
        finally:
            with self._cond:
                self._clients -= 1
            conn.close()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._sock.close()


class H264UdpStreamer:
    """H.264 in MPEG-TS over UDP to port on one host: set_destination(host), e.g.
    the ground station's address from the command link; None sends nothing (and
    costs nothing). An ffmpeg process (libx264, ultrafast + zerolatency: no
    B-frames, no lookahead) reads raw frames on stdin; it is started for each
    destination or frame size, and again (at most once a second) if it dies. A
    keyframe every gop_s with the stream headers repeated, so a receiver that
    joins late or lost packets has a whole picture again within gop_s.

    The Orin Nano has no hardware H.264 encoder: libx264 took up to ~10 ms a
    1280x720 frame on its CPU (every frame a keyframe; others cost less).
    """

    def __init__(self, port, width=1280, fps=15.0, kbps=2500, gop_s=1.0, ffmpeg="ffmpeg"):
        self.ffmpeg = shutil.which(ffmpeg)
        if self.ffmpeg is None:
            raise RuntimeError(f"H.264 video needs the {ffmpeg} program")
        self.port, self.width, self.fps, self.kbps, self.gop_s = port, width, fps, kbps, gop_s
        self._min_dt = 1.0 / fps
        self._t_next = 0.0                       # publish() takes no frame before this (monotonic)
        self._cond = threading.Condition()
        self._frame, self._frame_id = None, 0   # newest published frame (BGR)
        self._host = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_destination(self, host):
        with self._cond:
            if host != self._host:
                self._host = host
                self._cond.notify_all()

    def publish(self, frame):
        """Offer the newest frame (BGR). Cheap: a copy only while there is a destination,
        and at most fps a second."""
        now = time.monotonic()
        with self._cond:
            if self._host is None or self._closed or now < self._t_next:
                return
            self._t_next = max(self._t_next, now - self._min_dt) + self._min_dt
            self._frame = frame.copy()
            self._frame_id += 1
            self._cond.notify_all()

    def _command(self, host, w, h):
        return [self.ffmpeg, "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", f"{self.fps:g}",
                "-use_wallclock_as_timestamps", "1", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
                "-b:v", f"{self.kbps}k", "-maxrate", f"{self.kbps}k", "-bufsize", f"{self.kbps // 2}k",
                "-g", str(max(1, round(self.gop_s * self.fps))), "-x264-params", "repeat-headers=1",
                "-fps_mode", "passthrough",
                "-f", "mpegts", "-muxdelay", "0", "-flush_packets", "1",
                f"udp://{host}:{self.port}?pkt_size=1316"]

    @staticmethod
    def _stop(proc):
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    def _run(self):
        proc, key, done, t_start = None, None, 0, -1.0   # key: (host, (w, h)) of the running ffmpeg
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._closed or self._frame_id != done
                                        or (proc is not None and self._host != key[0]), timeout=1.0)
                    if self._closed:
                        return
                    host, frame, new = self._host, self._frame, self._frame_id != done
                    done = self._frame_id
                if proc is not None and (host != key[0] or proc.poll() is not None):
                    self._stop(proc)
                    proc = None
                if host is None or not new:
                    continue
                h, w = frame.shape[:2]
                if w > self.width:   # x264 wants even sizes
                    frame = cv2.resize(frame, (self.width // 2 * 2, round(h * self.width / w) // 2 * 2),
                                       interpolation=cv2.INTER_AREA)
                    h, w = frame.shape[:2]
                if proc is not None and key[1] != (w, h):
                    self._stop(proc)
                    proc = None
                if proc is None:
                    if time.monotonic() - t_start < 1.0:
                        continue   # it just died: try again with a later frame
                    t_start = time.monotonic()
                    proc = subprocess.Popen(self._command(host, w, h), stdin=subprocess.PIPE)
                    key = (host, (w, h))
                try:
                    proc.stdin.write(frame.tobytes())
                except OSError:      # ffmpeg died: restarted with a later frame
                    self._stop(proc)
                    proc = None
        finally:
            if proc is not None:
                self._stop(proc)

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout=5.0)


class Mp4Recorder:
    """The published frames into an MP4 file at path, at most fps a second (frames
    in between are skipped), each stamped with its wall-clock time: it plays back in
    real time whatever the loop's rate, and a frame at video time v was published at
    t0 + v (t0: time.time() at the first frame, for matching a log).

    H.264 (libx264, ultrafast, constant quality crf) through PyAV, which plays
    anywhere, as fragmented MP4 with a keyframe every second: a process killed before
    close() leaves a file that plays up to its last second. Without PyAV OpenCV's MPEG-4 Part 2 at a fixed fps (frames repeated or
    dropped to keep time), which VLC plays but browsers may not. Encoded in a
    background thread from the newest frame: if it can't keep up it skips frames
    rather than delay the loop. close() finishes the file.
    """

    def __init__(self, path, fps=30.0, width=1280, crf=23):
        self.path, self.fps, self.width, self.crf = path, fps, width, crf
        self.t0 = None
        self.frames = 0                          # written so far
        self._min_dt = 1.0 / fps
        self._t_next = 0.0
        self._cond = threading.Condition()
        self._frame, self._t, self._frame_id = None, None, 0
        self._closed = False
        try:
            import av
            self._av = av
        except ImportError:
            self._av = None
        self.codec = "h264" if self._av is not None else "mp4v"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def publish(self, frame):
        """Offer the newest frame (BGR): copied at most fps a second."""
        now = time.monotonic()
        with self._cond:
            if self._closed or now < self._t_next:
                return
            self._t_next = max(self._t_next, now - self._min_dt) + self._min_dt
            self._frame, self._t = frame.copy(), time.time()
            self._frame_id += 1
            self._cond.notify_all()

    def _open(self, w, h):
        if self._av is not None:
            out = self._av.open(self.path, "w", options={"movflags": "frag_keyframe+empty_moov+default_base_moof",
                                                         "flush_packets": "1"})   # on disk as it goes
            stream = out.add_stream("libx264", rate=round(self.fps))
            stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
            stream.codec_context.time_base = stream.time_base = fractions.Fraction(1, 1000)  # pts: ms of wall clock
            # one encoder thread: x264's own took ~1.5x the CPU (83 vs 54 % of a core, 1280x868 at 30 fps)
            stream.options = {"preset": "ultrafast", "crf": str(self.crf), "g": str(max(1, round(self.fps))),
                              "threads": "1"}
            return out, stream
        out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not out.isOpened():
            raise RuntimeError(f"can't write {self.path}")
        return out, None

    def _write(self, out, stream, frame, t):
        if stream is not None:
            vf = self._av.VideoFrame.from_ndarray(frame, format="bgr24")
            vf.pts = round((t - self.t0) * 1000)
            for packet in stream.encode(vf):
                out.mux(packet)
            self.frames += 1
            return
        due = round((t - self.t0) * self.fps) + 1 - self.frames   # fixed rate: repeat or drop
        for _ in range(max(0, due)):
            out.write(frame)
            self.frames += 1

    def _run(self):
        out, stream, size, done, last_pts = None, None, None, 0, -1
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._closed or self._frame_id != done)
                    if self._frame_id == done:   # closed, nothing new
                        return
                    frame, t, done = self._frame, self._t, self._frame_id
                h, w = frame.shape[:2]
                if w > self.width:   # x264 wants even sizes
                    frame = cv2.resize(frame, (self.width // 2 * 2, round(h * self.width / w) // 2 * 2),
                                       interpolation=cv2.INTER_AREA)
                elif w % 2 or h % 2:
                    frame = frame[:h // 2 * 2, :w // 2 * 2]
                if out is None:
                    self.t0, size = t, frame.shape[:2]
                    out, stream = self._open(frame.shape[1], frame.shape[0])
                elif frame.shape[:2] != size:
                    frame = cv2.resize(frame, (size[1], size[0]), interpolation=cv2.INTER_AREA)
                if stream is not None and round((t - self.t0) * 1000) <= last_pts:
                    continue
                self._write(out, stream, frame, t)
                last_pts = round((t - self.t0) * 1000)
        finally:
            if out is not None:
                if stream is not None:
                    for packet in stream.encode():
                        out.mux(packet)
                    out.close()
                else:
                    out.release()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout=10.0)
