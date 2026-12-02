"""Slide a ring onto your finger and vanish. Follows your hands, not the ring."""
import argparse
import itertools
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pyvirtualcam
from mediapipe.tasks.python import BaseOptions, vision

LINUX = sys.platform.startswith("linux")
MODELS = Path(__file__).parent / "models"
FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17)] + [
    b for f in FINGERS.values() for b in zip(f, f[1:])]
LOST_GRACE = 0.5       # seconds a hand may disappear before we forget it
VANISH_SECONDS = 1.5
APPEAR_SECONDS = 0.9


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------- tracking

class Hand:
    def __init__(self):
        self.pts = None
        self.seen = -1e9
        self.pinching = False
        self.open_frames = 0

    def alive(self, t):
        return self.pts is not None and t - self.seen < LOST_GRACE

    def update(self, pts, t):
        if not self.alive(t):
            self.pinching, self.open_frames = False, 0
        self.pts, self.seen = pts, t
        gap = dist(pts[4], pts[8]) / self.palm
        if gap < 0.42:   # fingers stay apart by the width of a real ring
            self.pinching, self.open_frames = True, 0
        elif self.pinching and gap > 0.6:
            self.open_frames += 1
            if self.open_frames >= 4:
                self.pinching = False
        else:
            self.open_frames = 0

    @property
    def palm(self):
        # the larger of palm length/width, so it survives foreshortening
        return max(dist(self.pts[0], self.pts[9]), 1.4 * dist(self.pts[5], self.pts[17]), 1.0)

    @property
    def pinch_point(self):
        return (self.pts[4] + self.pts[8]) / 2

    def extended(self, finger):
        mcp, pip, _, tip = FINGERS[finger]
        return dist(self.pts[tip], self.pts[0]) > 1.12 * dist(self.pts[pip], self.pts[0])

    def along(self, finger, u):
        """Point on a finger: u=0 is the tip, u=1 the knuckle. Also returns unit direction to the tip."""
        path = self.pts[list(FINGERS[finger])[::-1]]
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        target = float(np.clip(u, 0, 1)) * seg.sum()
        for i, length in enumerate(seg):
            if target <= length or i == 2:
                direction = (path[i] - path[i + 1]) / max(length, 1e-6)
                return path[i] - direction * min(target, length), direction
            target -= length

    def project(self, finger, p):
        """(u, distance) of the closest point on the finger to p."""
        us = np.linspace(0, 1, 25)
        ds = [dist(self.along(finger, u)[0], p) for u in us]
        i = int(np.argmin(ds))
        return float(us[i]), ds[i]


class Tracker:
    def __init__(self):
        def opts(name):
            return BaseOptions(model_asset_path=str(MODELS / name))
        video = vision.RunningMode.VIDEO
        self.hand_model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=opts("hand_landmarker.task"), running_mode=video, num_hands=2))
        self.pose_model = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=opts("pose_landmarker_full.task"), running_mode=video))
        self.seg_model = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=opts("selfie_segmenter.tflite"), running_mode=video))
        self.pool = ThreadPoolExecutor(3)
        self.ts = 0
        self.hands = {"Left": Hand(), "Right": Hand()}
        self.pose = None
        self.pose_seen = -1e9

    def update(self, frame, t):
        h, w = frame.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.ts = max(self.ts + 1, int(t * 1000))
        hands = self.pool.submit(self.hand_model.detect_for_video, image, self.ts)
        pose = self.pool.submit(self.pose_model.detect_for_video, image, self.ts)
        seg = self.pool.submit(self.seg_model.segment_for_video, image, self.ts)
        hands, pose, seg = hands.result(), pose.result(), seg.result()

        self._assign_hands([(c[0].category_name, np.array([(p.x * w, p.y * h) for p in lm], np.float32))
                            for c, lm in zip(hands.handedness, hands.hand_landmarks)], t)
        self._update_pose(pose.pose_landmarks, w, h, t)
        mask = np.squeeze(seg.confidence_masks[0].numpy_view()).astype(np.float32)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h))
        return self._add_limbs(np.clip((mask - 0.3) / 0.4, 0, 1), t)

    def _assign_hands(self, found, t):
        """Match detections to slots by continuity first, then by handedness label."""
        def cost(label, slot, pts):
            hand = self.hands[slot]
            if hand.alive(t):
                return dist(hand.pts[0], pts[0]) / hand.palm
            return 0.5 if label == slot else 2.0
        best = min(itertools.permutations(self.hands, len(found)),
                   key=lambda slots: sum(cost(l, s, p) for s, (l, p) in zip(slots, found)))
        for slot, (_, pts) in zip(best, found):
            self.hands[slot].update(pts, t)

    def _update_pose(self, poses, w, h, t):
        if not poses:
            return
        pts = np.array([(p.x * w, p.y * h, p.visibility or 0) for p in poses[0]], np.float32)
        # reject guesses: shoulders must be visible, below the nose and wider apart than the head
        span = abs(pts[11, 0] - pts[12, 0])
        if min(pts[11, 2], pts[12, 2]) < 0.4 or min(pts[11, 1], pts[12, 1]) < pts[0, 1] + 0.1 * span \
                or span < 1.1 * dist(pts[7], pts[8]):
            return
        fresh = self.pose is None or t - self.pose_seen > LOST_GRACE
        if not fresh:
            # smooth when still, responsive when moving
            move = np.linalg.norm(pts[:, :2] - self.pose[:, :2], axis=1, keepdims=True)
            pts = self.pose + (pts - self.pose) * np.clip(move / 25, 0.25, 1.0)
        self.pose, self.pose_seen = pts, t

    def _add_limbs(self, mask, t):
        """The selfie model often loses raised hands and forearms; paint them back in."""
        extra = np.zeros(mask.shape, np.uint8)
        for hand in self.hands.values():
            if hand.alive(t):
                draw_hand(extra, hand)
        if self.pose is not None and t - self.pose_seen < LOST_GRACE:
            thick = int(max(8, 0.2 * dist(self.pose[11], self.pose[12])))
            for a, b in ((11, 13), (13, 15), (12, 14), (14, 16)):
                if self.pose[a, 2] > 0.5 and self.pose[b, 2] > 0.5:
                    cv2.line(extra, *(tuple(int(v) for v in self.pose[i, :2]) for i in (a, b)), 255, thick, cv2.LINE_AA)
        return np.maximum(mask, extra.astype(np.float32) / 255)


def draw_hand(mask, hand):
    pts = hand.pts.astype(np.int32)
    thick = int(max(4, 0.24 * hand.palm))
    cv2.fillConvexPoly(mask, cv2.convexHull(pts[[0, 1, 5, 9, 13, 17]]), 255, cv2.LINE_AA)
    for a, b in HAND_BONES:
        cv2.line(mask, tuple(map(int, pts[a])), tuple(map(int, pts[b])), 255, thick, cv2.LINE_AA)


# ---------------------------------------------------------------- drawing

def blend(under, over, alpha):
    return cv2.blendLinear(over, under, alpha, 1 - alpha)


def glow(img, center, radius, strength, color=(40, 140, 255)):
    radius = int(radius)
    if radius < 2 or strength <= 0:
        return
    h, w = img.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    xa, ya, xb, yb = max(0, cx - radius), max(0, cy - radius), min(w, cx + radius), min(h, cy + radius)
    if xa >= xb or ya >= yb:
        return
    yy, xx = np.mgrid[ya:yb, xa:xb]
    fall = np.clip(1 - np.hypot(xx - cx, yy - cy) / radius, 0, 1) ** 2 * strength
    roi = img[ya:yb, xa:xb].astype(np.float32) + fall[..., None] * np.array(color, np.float32)
    img[ya:yb, xa:xb] = np.clip(roi, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- background

class Plate:
    """What the room looks like without you."""

    def __init__(self):
        self.bg = None
        self.clean = False
        self.capture_at = None   # when a requested capture starts
        self.samples = []
        self.last_fill = -1e9

    def request_capture(self, t, delay=5.0):
        self.capture_at, self.samples = t + delay, []

    def update(self, frame, mask, t, allow_learning):
        if self.bg is None:
            self.bg = frame.copy()
            self.streak = np.zeros(mask.shape, np.uint8)
            self.known = np.zeros(mask.shape, np.uint8)
        if self.capture_at is not None:
            if t >= self.capture_at:
                self.samples.append(frame.copy())
                if len(self.samples) >= 25:
                    self.bg = np.median(np.stack(self.samples), axis=0).astype(np.uint8)
                    self.known[:] = 255
                    self.clean, self.capture_at, self.samples = True, None, []
            return
        if self.clean or not allow_learning:
            return
        # learn only pixels that have been person-free for a while
        person = cv2.dilate((mask > 0.1).astype(np.uint8), np.ones((31, 31), np.uint8))
        self.streak = np.where(person > 0, 0, cv2.add(self.streak, 1)).astype(np.uint8)
        sure = (self.streak > 15).astype(np.uint8) * 255
        cv2.copyTo(frame, sure, self.bg)
        self.known = cv2.bitwise_or(self.known, sure)
        if t - self.last_fill > 1.0:
            self.last_fill = t
            self._fill_unknown()

    def _fill_unknown(self):
        unknown = cv2.bitwise_not(self.known)
        if not unknown.any() or not self.known.any():
            return
        h, w = unknown.shape
        small = cv2.resize(self.bg, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        hole = cv2.dilate(cv2.resize(unknown, (w // 8, h // 8), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
        filled = cv2.resize(cv2.GaussianBlur(cv2.inpaint(small, hole, 5, cv2.INPAINT_TELEA), (0, 0), 1), (w, h))
        cv2.copyTo(filled, unknown, self.bg)

    def matched(self, frame, mask):
        """The plate, colour-corrected to the camera's current exposure."""
        f, b = frame[::8, ::8].astype(np.float32), self.bg[::8, ::8].astype(np.float32)
        ok = (mask[::8, ::8] < 0.05) & (self.known[::8, ::8] > 0)
        if ok.sum() < 200:
            return self.bg
        gain = np.clip(np.median(f[ok], axis=0) / np.maximum(np.median(b[ok], axis=0), 1), 0.75, 1.33)
        return cv2.convertScaleAbs(self.bg) if np.allclose(gain, 1, atol=0.01) else \
            np.clip(self.bg * gain.astype(np.float32), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the effect

class AshNazg:
    def __init__(self):
        self.track = Tracker()
        self.plate = Plate()
        rng = np.random.default_rng(1)
        noise = sum(cv2.resize(rng.random((n * 9, n * 16), np.float32), (640, 360), interpolation=cv2.INTER_CUBIC) / k
                    for k, n in ((1, 1), (2, 3), (4, 8)))
        self.noise = cv2.normalize(noise, None, 0, 1, cv2.NORM_MINMAX)
        self.t = None
        self.reset()

    def reset(self):
        # VISIBLE -> VANISHING -> VANISHED -> APPEARING -> VISIBLE
        self.state = "APPEARING"
        self.stroke = None      # (moving hand, hand with the finger, finger) while a slide is in progress
        self.u = 0.0            # where along the finger: 0 tip, 1 knuckle
        self.started = 0.0
        self.ready_frames = 0
        self.together = False   # are the hands close? Keeps its value while either is out of sight
        self.apart_frames = 0
        self.ring = None        # where the ring must be
        self.vanish = getattr(self, "vanish", 0.0)   # 0 visible .. 1 gone; animates back after a reset
        self.origin = None

    # ---- gesture

    def find_grip(self, alive):
        """The pinch closest to a finger of the other hand: (u, hand, other, finger), or None."""
        best = None
        for name, hand in alive.items():
            if not hand.pinching:
                continue
            for other, target in alive.items():
                if other == name:
                    continue
                for finger in FINGERS:
                    if target.extended(finger):
                        u, d = target.project(finger, hand.pinch_point)
                        d /= target.palm
                        if d < 0.35 and (best is None or d < best[0]):
                            best = d, u, name, other, finger
        return best and best[1:]

    def watch_hands(self, t):
        """Update self.together. Returns True on the frame the hands are confirmed to have parted."""
        a, b = self.track.hands.values()
        if a.pts is None or b.pts is None or a.seen != t or b.seen != t:
            return False            # a hidden hand tells us nothing
        gap = np.linalg.norm(a.pts[:, None] - b.pts[None], axis=2).min() / max(a.palm, b.palm)
        self.apart_frames = self.apart_frames + 1 if gap > 1.0 else 0
        if gap < 0.5:
            self.together = True
        elif self.apart_frames >= 5 and self.together:
            self.together = False
            return True
        return False

    def step(self, t, dt):
        parted = self.watch_hands(t)
        if self.state == "VISIBLE":
            if self.slid_on(t):
                self.state, self.stroke, self.together = "VANISHING", None, True
        elif self.state == "VANISHING":
            self.vanish = min(1.0, self.vanish + dt / VANISH_SECONDS)
            if self.vanish >= 1:
                self.state = "VANISHED"
        elif self.state == "VANISHED":
            if parted:
                self.state = "APPEARING"
        elif self.state == "APPEARING":
            self.vanish = max(0.0, self.vanish - dt / APPEAR_SECONDS)
            if self.vanish <= 0:
                self.state, self.ready_frames = "VISIBLE", 0

    def slid_on(self, t):
        """True when a pinch has slid from a fingertip of the other hand down to its knuckle."""
        alive = {k: h for k, h in self.track.hands.items() if h.alive(t)}
        if self.stroke is None:
            grip = self.find_grip(alive)
            # it has to begin at the tip, and rest there for a moment
            self.ready_frames = self.ready_frames + 1 if grip is not None and grip[0] < 0.3 else 0
            if self.ready_frames >= 3:
                self.u, *pair = grip
                self.stroke, self.started, self.ready_frames = tuple(pair), t, 0
            return False

        name, other, finger = self.stroke
        hand, target = alive.get(name), alive.get(other)
        if t - self.started > 4.0:
            self.stroke = None
            return False
        if hand is None or target is None or not hand.pinching:
            # overlapping hands often hide one another: trust a slide that was nearly finished,
            # but a hand we can see has simply let go
            hidden = hand is None or target is None
            self.stroke = None
            return hidden and self.u > 0.45
        u, d = target.project(finger, hand.pinch_point)
        if d > 0.6 * target.palm:
            self.stroke = None      # wandered off sideways
            return False
        self.u += (u - self.u) * 0.5
        self.ring = target.along(finger, self.u)[0]
        return self.u > 0.6

    def toggle(self, frame):
        """Keyboard override."""
        if self.ring is None:
            self.ring = np.array([frame.shape[1] / 2, frame.shape[0] / 2], np.float32)
        self.state = "VANISHING" if self.state in ("VISIBLE", "APPEARING") else "APPEARING"
        self.stroke = None

    # ---- drawing

    def composite(self, frame, scene, mask, t):
        if self.vanish <= 0:
            return scene
        bg = self.plate.matched(frame, mask)
        if self.vanish >= 1:
            if self.plate.clean:
                return bg.copy()
            a = cv2.GaussianBlur(cv2.dilate(mask, np.ones((25, 25), np.uint8)), (21, 21), 0)
            return blend(frame, bg, a)
        return self.dissolve(scene, bg, mask, t)

    def dissolve(self, scene, bg, mask, t):
        h, w = mask.shape
        p = self.vanish
        ox, oy = self.origin if self.origin is not None else (w / 2, h / 2)
        sw, sh = w // 2, h // 2
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        away = np.hypot(xx - ox / 2, yy - oy / 2)
        body = cv2.dilate(cv2.resize(mask, (sw, sh)), np.ones((13, 13), np.uint8))
        inside = body > 0.1
        far = float(away[inside].max()) if inside.any() else float(away.max())
        field = away / max(far, 1) * 0.7 + cv2.resize(self.noise, (sw, sh)) * 0.3
        front = p * 1.15 - 0.08
        # everything still visible is dragged towards the ring just ahead of the front
        near = np.exp(-np.clip(field - front, 0, 1) * 9) * math.sin(p * math.pi)
        pull = 1 + near * 0.35
        swirl = near * 0.35
        dx, dy = (xx - ox / 2) * pull, (yy - oy / 2) * pull
        c, s = np.cos(swirl), np.sin(swirl)
        sx, sy = c * dx - s * dy + ox / 2, s * dx + c * dy + oy / 2
        warped = cv2.remap(scene, cv2.resize(sx * 2, (w, h)), cv2.resize(sy * 2, (w, h)), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        # masks are soft, so half resolution is enough for them
        small = cv2.resize(mask, (sw, sh))
        person = cv2.remap(small, sx, sy, cv2.INTER_LINEAR)
        alpha = cv2.resize(person * np.clip((field - front) / 0.04, 0, 1), (w, h))
        hole = cv2.resize(cv2.GaussianBlur(body, (11, 11), 0), (w, h))
        # the original silhouette is replaced by the plate; the rest of the room stays live
        out = blend(blend(scene, bg, hole), warped, alpha)
        edge = np.exp(-((field - front) / 0.035) ** 2) * person
        ember = cv2.GaussianBlur(edge, (0, 0), 3) * 0.8 + edge
        ember = np.clip(ember[..., None] * np.array([25, 120, 255], np.float32), 0, 255).astype(np.uint8)
        out = cv2.add(out, cv2.resize(ember, (w, h)))
        if p < 1 / 3:
            glow(out, (ox, oy), 0.35 * h, 1.2 * max(0.0, 1 - p * 3), (120, 200, 255))
        return out

    # ---- main entry

    def process(self, frame, t):
        dt = min(0.05, t - self.t) if self.t is not None else 1 / 30
        self.t = t
        mask = self.track.update(frame, t)
        self.step(t, dt)
        if self.ring is not None and 0 < self.vanish < 1:
            self.origin = self.ring.copy()
        self.plate.update(frame, mask, t, allow_learning=True)
        if self.plate.capture_at is not None:
            return frame.copy()
        return self.composite(frame, frame, mask, t)


# ---------------------------------------------------------------- preview

def hud(img, fx, t, fps, debug, mirror):
    if fx.plate.capture_at is not None:
        left = fx.plate.capture_at - t
        msg = f"Step out of frame: {math.ceil(left)}" if left > 0 else "Hold on, capturing the empty room..."
    elif not fx.plate.clean:
        msg = "B: capture empty room (cleaner vanish)"
    else:
        msg = ""
    if msg:
        cv2.putText(img, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 210, 255), 2, cv2.LINE_AA)
    if debug:
        w = img.shape[1]
        for name, hand in fx.track.hands.items():
            if hand.alive(t):
                for x, y in hand.pts:
                    x = w - 1 - x if mirror else x
                    cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0) if hand.pinching else (255, 160, 0), -1)
        if fx.stroke is not None and fx.ring is not None:
            x = w - 1 - fx.ring[0] if mirror else fx.ring[0]
            cv2.circle(img, (int(x), int(fx.ring[1])), 18, (0, 255, 0), 2, cv2.LINE_AA)
        phase = "sliding " + fx.stroke[2] if fx.stroke else ("hands together" if fx.together else "hands apart")
        info = f"{fx.state} | {phase} u={fx.u:.2f} vanish={fx.vanish:.2f} {fps:.0f}fps"
        cv2.putText(img, info, (20, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", default="/dev/video0" if LINUX else "0", help="device path or index")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--output", nargs="?", const="auto", metavar="DEVICE",
                    help="also stream to a virtual camera: e.g. /dev/video10 on Linux; no value needed on macOS (OBS)")
    args = ap.parse_args()
    if args.output and args.output.startswith("/dev/") and not Path(args.output).exists():
        raise SystemExit(f"{args.output} doesn't exist: load v4l2loopback first")

    source = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2 if LINUX else cv2.CAP_AVFOUNDATION)
    if LINUX:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Can't open {args.camera} (is another app using it?)")

    print("B: capture empty room   V: vanish/return   R: reset   D: debug   M: mirror   Q: quit")
    fx = AshNazg()
    virtual = None
    if args.output:
        virtual = pyvirtualcam.Camera(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 30,
                                      device=None if args.output == "auto" else args.output,
                                      fmt=pyvirtualcam.PixelFormat.BGR)
        print("Streaming to", virtual.device)
    start, fps, debug, mirror = time.monotonic(), 30.0, False, True
    last = start
    title = "Ash Nazg"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, args.width, args.height)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped sending frames.")
                break
            now = time.monotonic()
            fps += (1 / max(now - last, 1e-3) - fps) * 0.1
            last = now
            t = now - start
            out = fx.process(frame, t)
            if virtual is not None:
                virtual.send(out)   # unmirrored and without the on-screen text
            view = cv2.flip(out, 1) if mirror else out.copy()
            hud(view, fx, t, fps, debug, mirror)
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("b"):
                fx.plate.request_capture(t)
            elif key == ord("r"):
                fx.reset()
            elif key == ord("v"):
                fx.toggle(frame)
            elif key == ord("d"):
                debug = not debug
            elif key == ord("m"):
                mirror = not mirror
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if virtual is not None:
            virtual.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
