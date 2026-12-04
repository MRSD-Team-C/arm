"""Which tracked red circle visual_servo follows, and how its position is filtered.

A selector picks one Track out of CircleTracker.update()'s {id: Track} every
frame. visual_servo only looks at `selector.track` and at whether it changed,
so manual selection (type an ID, or pick one remotely: real.remote_link)
and automatic selection (--single, largest circle) share one control loop.

Selectors hold on to the Track *object*, not just its ID: CircleTracker hands
out the smallest free ID, so a new circle confirmed in the same frame the
selected one expires gets that same ID, and following the ID would silently
switch the arm to a different circle.
"""

import math
import time

import numpy as np

from legacy.red_circle_detector import IdInput, draw, draw_tracks


def visible_ids(tracks):
    return sorted(tid for tid, trk in tracks.items() if trk.visible)


class _Selector:
    def __init__(self):
        self.track = None  # Track being followed (visible or missing), None if none

    def _drop_if_gone(self, tracks):
        """Forget the followed track once the tracker no longer has it under its ID. True if dropped."""
        if self.track is not None and tracks.get(self.track.id) is not self.track:
            print(f"target #{self.track.id} gone -- selection cleared")
            self.track = None
            return True
        return False

    def release(self):
        """Stop following the current track (the arm holds, then returns home). True if there was one."""
        if self.track is None:
            return False
        print("selection released -- holding, then returning home")
        self.track = None
        return True


class ManualSelector(_Selector):
    """Follow the circle whose ID was typed in the video window, or that was picked
    remotely (real.remote_link commands: a click, an ID, release); 0 + Enter releases it.

    A click selects the visible circle nearest to it, if its center is within
    max(click_radius_scale * radius, click_px) of the click.
    """

    def __init__(self, hint_period_s=1.0, remote=False, click_px=40.0, click_radius_scale=1.5):
        super().__init__()
        self.id_input = IdInput()
        self.hint_period_s = hint_period_s
        self.click_px = click_px
        self.click_radius_scale = click_radius_scale
        self.remote = remote
        self.how_to_select = ("click a circle in the ground station, or type an ID + Enter in the video window"
                              if remote else "type an ID + Enter in the video window")
        self.results = {}  # seq -> outcome of each command handled by the latest update()
        self._t_hint = 0.0

    def update(self, tracks, key, now=None, commands=(), frame_size=None):
        """Feed one frame's tracks, cv2.waitKey code and remote commands. Returns True if the followed track changed.

        `commands` are real.remote_link.Command; select_at, select_id, release
        and home (= release) are handled here, with their outcome left in
        self.results[seq] ("ok", "no circle", "no such id"); other ops are
        ignored. `frame_size` = (width, height) maps select_at's normalized
        point to pixels.
        """
        now = time.time() if now is None else now
        changed = self._drop_if_gone(tracks)
        before = self.track
        entered = self.id_input.feed(key)
        if entered == 0:
            self.release()
        elif entered is not None:
            self._select_id(tracks, entered)
        self.results = {}
        for cmd in commands:
            if cmd.op == "select_at":
                w, h = frame_size
                self.results[cmd.seq] = self._select_at(tracks, cmd.u * w, cmd.v * h)
            elif cmd.op == "select_id":
                self.results[cmd.seq] = self._select_id(tracks, cmd.id)
            elif cmd.op in ("release", "home"):
                self.release()
                self.results[cmd.seq] = "ok"
        if self.track is None and now - self._t_hint >= self.hint_period_s:
            self._t_hint = now
            print(f"no target selected -- {self.how_to_select}. "
                  f"visible IDs: {visible_ids(tracks) or 'none'}")
        return changed or self.track is not before

    def _select_id(self, tracks, tid):
        trk = tracks.get(tid)
        if trk is None:
            print(f"no circle with ID {tid} -- visible IDs: {visible_ids(tracks) or 'none'}")
            return "no such id"
        if trk is not self.track:
            print(f"selected target #{tid}")
            self.track = trk
        return "ok"

    def _select_at(self, tracks, x, y):
        hits = []
        for trk in tracks.values():
            if trk.visible:
                dist = math.hypot(trk.det.u - x, trk.det.v - y)
                if dist <= max(self.click_radius_scale * trk.det.radius, self.click_px):
                    hits.append((dist, trk))
        if not hits:
            print(f"no circle at the click ({x:.0f}, {y:.0f}) px -- visible IDs: {visible_ids(tracks) or 'none'}")
            return "no circle"
        trk = min(hits, key=lambda hit: hit[0])[1]
        if trk is not self.track:
            print(f"selected target #{trk.id} (clicked)")
            self.track = trk
        return "ok"

    def draw(self, frame, tracks, fps):
        # Remote: the ground station shows the selection; the video keeps only the circles.
        draw_tracks(frame, tracks, self.track.id if self.track else None, self.id_input.buffer, fps,
                    header=not self.remote)


class LargestSelector(_Selector):
    """Follow the largest visible circle, no input needed.

    Sticks with the followed circle while it is visible, so two circles of
    about the same size don't make it flip between them; switches to the
    largest visible one only while the followed one is missing (or before
    there is one). A missing circle with nothing else in view is kept, so
    tracking resumes when it reappears.
    """

    def update(self, tracks, key=None, now=None, commands=(), frame_size=None):
        """Feed one frame's tracks (key and commands are ignored). Returns True if the followed track changed."""
        changed = self._drop_if_gone(tracks)
        if self.track is None or not self.track.visible:
            visible = [trk for trk in tracks.values() if trk.visible]
            if visible:
                self.track = max(visible, key=lambda trk: trk.det.radius)
                print(f"following circle #{self.track.id} (largest in view)")
                changed = True
        return changed

    def draw(self, frame, tracks, fps):
        draw(frame, self.track.det if self.track is not None and self.track.visible else None, fps)


class TargetFilter:
    """Jump gate + EMA on the target position in the robot base frame.

    A detection further than max_jump_m from the filtered position is ignored
    as spurious, unless that happens accept_frames times in a row (the target
    really moved): then the filter re-seeds on it. reset() forgets the
    position, so the next detection is taken as is -- after the target was
    lost or switched, its new position must not be gated against the stale
    one (which would reject it forever if it moved).
    """

    def __init__(self, smoothing, max_jump_m, accept_frames, initial):
        self.smoothing = smoothing
        self.max_jump_m = max_jump_m
        self.accept_frames = accept_frames
        self.position = np.array(initial, dtype=float)
        self.valid = False  # position comes from a detection since the last reset()
        self._rejected = 0  # consecutive detections rejected by the jump gate

    def reset(self):
        self.valid, self._rejected = False, 0

    def update(self, raw):
        """Feed one detection. Returns True if it was accepted (self.position updated)."""
        raw = np.asarray(raw, dtype=float)
        if self.valid:
            jump = float(np.linalg.norm(raw - self.position))
            if jump > self.max_jump_m:
                self._rejected += 1
                if self._rejected < self.accept_frames:
                    print(f"detection jumped {jump:.3f} m -- ignoring as spurious")
                    return False
                print(f"detection jumped {jump:.3f} m for {self._rejected} frames -- accepting new target")
                self.valid = False
        self.position = (self.smoothing * raw + (1 - self.smoothing) * self.position
                         if self.valid else raw)
        self.valid, self._rejected = True, 0
        return True
