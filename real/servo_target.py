"""Which tracked red circle visual_servo follows, and how its position is filtered.

A selector picks one Track out of CircleTracker.update()'s {id: Track} every
frame. visual_servo only looks at `selector.track` and at whether it changed,
so manual selection (type an ID) and automatic selection (--single, largest
circle) share one control loop.

Selectors hold on to the Track *object*, not just its ID: CircleTracker hands
out the smallest free ID, so a new circle confirmed in the same frame the
selected one expires gets that same ID, and following the ID would silently
switch the arm to a different circle.
"""

import time

import numpy as np

from so101.red_circle_detector import IdInput, draw, draw_tracks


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


class ManualSelector(_Selector):
    """Follow the circle whose ID was typed in the video window; 0 + Enter releases it."""

    def __init__(self, hint_period_s=1.0):
        super().__init__()
        self.id_input = IdInput()
        self.hint_period_s = hint_period_s
        self._t_hint = 0.0

    def update(self, tracks, key, now=None):
        """Feed one frame's tracks and cv2.waitKey code. Returns True if the followed track changed."""
        now = time.time() if now is None else now
        changed = self._drop_if_gone(tracks)
        entered = self.id_input.feed(key)
        if entered == 0:
            if self.track is not None:
                print("selection released -- holding, then returning home")
                self.track, changed = None, True
        elif entered is not None:
            trk = tracks.get(entered)
            if trk is None:
                print(f"no circle with ID {entered} -- visible IDs: {visible_ids(tracks) or 'none'}")
            elif trk is not self.track:
                print(f"selected target #{entered}")
                self.track, changed = trk, True
        if self.track is None and now - self._t_hint >= self.hint_period_s:
            self._t_hint = now
            print("no target selected -- type an ID + Enter in the video window. "
                  f"visible IDs: {visible_ids(tracks) or 'none'}")
        return changed

    def draw(self, frame, tracks, fps):
        draw_tracks(frame, tracks, self.track.id if self.track else None, self.id_input.buffer, fps)


class LargestSelector(_Selector):
    """Follow the largest visible circle, no input needed.

    Sticks with the followed circle while it is visible, so two circles of
    about the same size don't make it flip between them; switches to the
    largest visible one only while the followed one is missing (or before
    there is one). A missing circle with nothing else in view is kept, so
    tracking resumes when it reappears.
    """

    def update(self, tracks, key=None, now=None):
        """Feed one frame's tracks (key is ignored). Returns True if the followed track changed."""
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
