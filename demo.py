#!/usr/bin/env python3
"""Carinae demo: run the full alert pipeline and record a demo video on any computer.

Two sources:

  python3 demo.py --source sim
      A synthetic pond scene. Detections come from the simulator (its ground truth with
      random misses and one glare false positive), NOT from a trained model. Use it to show
      how alerts are decided and what evidence is saved. Every frame is labelled SIMULATION.

  python3 demo.py --source pond_clip.mp4 --weights best.pt
      Replays real footage through your trained YOLO model on CPU (pip install ultralytics).
      Same alert logic, evidence files and dashboard as the Pi.

Outputs in --out: demo.mp4, alerts/*.jpg + *.json, carinae.db, keyframes/*.png.
For a live demo on the Pi itself, use carinae_detect.py --record.
"""
import argparse
import math
import random
from pathlib import Path

import cv2
import numpy as np

from carinae_detect import DISEASE_CUES, HEALTHY, AlertPolicy, Detection, open_db, save_alert
from overlay import SHORT, render

W, H, FPS = 1280, 720, 10


# ---------------------------------------------------------------- synthetic pond scene
class Shrimp:
    def __init__(self, kind, y, speed, enter, leave, length, phase=0.0, x0=None):
        self.kind, self.y, self.speed = kind, y, speed
        self.enter, self.leave, self.length, self.phase = enter, leave, length, phase
        self.x0 = x0 if x0 is not None else (-self.length if speed > 0 else W + self.length)

    def pose(self, t):
        if not self.enter <= t < self.leave:
            return None
        x = self.x0 + self.speed * (t - self.enter)
        if self.speed > 0:
            x = (x + self.length) % (W + 2 * self.length) - self.length
        else:
            x = (x - W - self.length) % -(W + 2 * self.length) + W + self.length
        y = self.y + 18 * math.sin(0.7 * t + self.phase)
        heading = 0.0 if self.speed > 0 else math.pi
        heading += 0.12 * math.sin(0.9 * t + self.phase)
        return x, y, heading


def _rot(pts, x, y, a):
    c, s = math.cos(a), math.sin(a)
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in pts]


def draw_shrimp(img, x, y, a, L, kind, t):
    """Draw a stylised shrimp facing angle a; return its bounding box (x, y, w, h)."""
    body = (150, 175, 195)
    head = body
    tail = body
    if kind == "yhv_yellow_head":
        head = (40, 200, 235)
    if kind == "tsv_red_tail":
        tail = (40, 40, 210)
    if kind == "wssv_white_spot":
        body = head = tail = (150, 160, 205)

    curl = 0.35 + 0.05 * math.sin(3 * t)
    segs = []
    for i in range(7):
        s = i / 6
        segs.append((-s * L * 0.85, curl * (s ** 2) * L * 0.6, (0.16 - 0.09 * s) * L))
    layer = img.copy()
    pts_all = []
    # legs and antennae
    for k in range(5):
        px, py, _ = segs[k]
        legs = _rot([(px, py + 0.08 * L), (px - 0.05 * L, py + 0.22 * L)], x, y, a)
        cv2.line(layer, tuple(map(int, legs[0])), tuple(map(int, legs[1])), (120, 140, 160), 2)
    for side in (-1, 1):
        ant = _rot([(0.18 * L, side * 0.03 * L), (0.6 * L, side * 0.18 * L - 0.05 * L),
                    (1.0 * L, side * 0.25 * L)], x, y, a)
        cv2.polylines(layer, [np.array(ant, np.int32)], False, (130, 150, 170), 1, cv2.LINE_AA)
        pts_all += ant
    # tail fan
    tx, ty, _ = segs[-1]
    fan = _rot([(tx, ty), (tx - 0.22 * L, ty - 0.12 * L), (tx - 0.25 * L, ty + 0.02 * L),
                (tx - 0.2 * L, ty + 0.16 * L)], x, y, a)
    cv2.fillPoly(layer, [np.array(fan, np.int32)], tail, cv2.LINE_AA)
    pts_all += fan
    # abdomen segments, tail to head
    for i in range(6, 0, -1):
        px, py, r = segs[i]
        (cx, cy), = _rot([(px, py)], x, y, a)
        color = tail if (kind == "tsv_red_tail" and i >= 5) else body
        cv2.ellipse(layer, (int(cx), int(cy)), (int(r * 1.1), int(r)), math.degrees(a), 0, 360,
                    color, -1, cv2.LINE_AA)
        pts_all.append((cx - r, cy - r))
        pts_all.append((cx + r, cy + r))
    # carapace (head)
    (hx, hy), = _rot([(0.05 * L, 0)], x, y, a)
    cv2.ellipse(layer, (int(hx), int(hy)), (int(0.24 * L), int(0.14 * L)), math.degrees(a), 0, 360,
                head, -1, cv2.LINE_AA)
    rostrum = _rot([(0.25 * L, -0.03 * L), (0.42 * L, -0.06 * L), (0.25 * L, 0.0)], x, y, a)
    cv2.fillPoly(layer, [np.array(rostrum, np.int32)], head, cv2.LINE_AA)
    (ex, ey), = _rot([(0.2 * L, -0.06 * L)], x, y, a)
    cv2.circle(layer, (int(ex), int(ey)), max(2, int(0.03 * L)), (20, 20, 20), -1, cv2.LINE_AA)
    pts_all += rostrum
    if kind == "wssv_white_spot":
        rng = random.Random(7)
        for _ in range(14):
            sx, sy = rng.uniform(-0.6, 0.2) * L, rng.uniform(-0.09, 0.09) * L
            (wx, wy), = _rot([(sx, sy + curl * max(0, -sx / L) ** 2 * L * 0.6)], x, y, a)
            cv2.circle(layer, (int(wx), int(wy)), max(2, int(0.025 * L)), (250, 250, 250), -1, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.85, img, 0.15, 0, img)
    xs, ys = [p[0] for p in pts_all], [p[1] for p in pts_all]
    x0, y0, x1, y1 = max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys))
    return (x0, y0, x1 - x0, y1 - y0)


def make_background():
    g = np.linspace(0, 1, H)[:, None, None]
    top, bottom = np.array([95, 110, 55.0]), np.array([45, 62, 30.0])
    bg = (top * (1 - g) + bottom * g) * np.ones((H, W, 3))
    noise = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 18, (H, W, 1)), (0, 0), 25)
    bg += noise[..., None]
    return np.clip(bg, 0, 255).astype(np.uint8)


class SimSource:
    """Scripted 40 s scene that exercises every branch of the alert rule."""
    caption = "SIMULATION: synthetic scene, detections from simulator (not a trained model)"

    def __init__(self, seconds=40):
        self.frames = int(seconds * FPS)
        self.bg = make_background()
        self.rng = random.Random(42)
        prt = np.random.default_rng(3)
        self.particles = prt.uniform([0, 0], [W, H], (160, 2))
        self.shrimp = [
            Shrimp(HEALTHY, 170, 38, 0, 99, 150, 0.0, x0=200),
            Shrimp(HEALTHY, 330, -30, 0, 99, 170, 1.3, x0=900),
            Shrimp(HEALTHY, 520, 26, 0, 99, 140, 2.1, x0=520),
            Shrimp(HEALTHY, 610, -42, 0, 99, 130, 0.7, x0=1100),
            # brief pass: red tail in view ~1 s -> evidence never reaches the threshold
            Shrimp("tsv_red_tail", 420, 1100, 10.0, 11.6, 150, 0.4, x0=-150),
            # lingering white-spot shrimp -> alert
            Shrimp("wssv_white_spot", 270, 80, 15.0, 99, 165, 0.9, x0=-40),
            # yellow-head shrimp -> second alert
            Shrimp("yhv_yellow_head", 450, -80, 26.0, 99, 160, 1.8, x0=W + 40),
        ]

    def __iter__(self):
        for i in range(self.frames):
            t = i / FPS
            img = self.bg.copy()
            for (px, py) in self.particles:
                yy = int((py + 6 * t) % H)
                cv2.circle(img, (int((px + 3 * math.sin(t + px)) % W), yy), 1, (150, 165, 140), -1)
            dets = []
            for s in self.shrimp:
                p = s.pose(t)
                if p is None:
                    continue
                box = draw_shrimp(img, p[0], p[1], p[2], s.length, s.kind, t + s.phase)
                if box[2] < 40 or box[3] < 30:
                    continue  # mostly out of frame
                sick = s.kind != HEALTHY
                if self.rng.random() > (0.75 if sick else 0.92):
                    continue  # missed detection
                label = s.kind
                if sick and self.rng.random() < 0.1:
                    label = HEALTHY  # occasional misclassification
                jit = [self.rng.uniform(-4, 4) for _ in range(4)]
                dets.append(Detection(label, self.rng.uniform(0.6, 0.93),
                                      tuple(v + j for v, j in zip(box, jit))))
            if 6.0 <= t < 6.3:  # glare on a healthy shrimp: 3-frame false positive
                cv2.circle(img, (380, 170), 26, (235, 245, 245), -1, cv2.LINE_AA)
                img[:] = cv2.GaussianBlur(img, (0, 0), 0.8)
                dets.append(Detection("wssv_white_spot", 0.52, (350, 140, 70, 60)))
            img = cv2.GaussianBlur(img, (3, 3), 0)  # water softness
            yield t, img, dets


class VideoSource:
    """Replay a real clip through a trained Ultralytics model on CPU."""

    def __init__(self, path, weights, threshold):
        from ultralytics import YOLO
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or FPS
        self.model = YOLO(weights)
        self.threshold = threshold
        self.caption = f"REPLAY: {Path(path).name} through {Path(weights).name}"

    def __iter__(self):
        i = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                return
            frame = cv2.resize(frame, (W, H))
            r = self.model(frame, conf=self.threshold, verbose=False)[0]
            dets = []
            for (x0, y0, x1, y1), sc, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                              r.boxes.cls.tolist()):
                dets.append(Detection(r.names[int(c)], float(sc), (x0, y0, x1 - x0, y1 - y0)))
            yield i / self.fps, frame, dets
            i += 1


# ---------------------------------------------------------------- run + record
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="sim", help="'sim' or a video file")
    ap.add_argument("--weights", help="trained .pt model, for video replay")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--min-hits", type=int, default=12)
    ap.add_argument("--cooldown", type=float, default=600)
    ap.add_argument("--out", default="demo_output")
    ap.add_argument("--keyframes", default="5,10.5,17.5,22,29.5,38", help="seconds to save as PNG")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "alerts").mkdir(parents=True, exist_ok=True)
    (out / "keyframes").mkdir(exist_ok=True)
    for old in list((out / "alerts").glob("*")) + list((out / "keyframes").glob("*")):
        old.unlink()
    db_path = out / "carinae.db"
    db_path.unlink(missing_ok=True)
    db = open_db(db_path)

    if args.source == "sim":
        src, fps = SimSource(), FPS
    else:
        if not args.weights:
            ap.error("--weights is required for video replay")
        src = VideoSource(args.source, args.weights, args.threshold)
        fps = src.fps
    policy = AlertPolicy(args.window, args.min_hits, args.cooldown)
    keyframes = sorted(float(k) for k in args.keyframes.split(",") if k)

    raw_path = out / "demo_raw.mp4"
    writer = None
    alerts, banner, banner_until = [], None, -1.0
    for t, frame, dets in src:
        for label, hits in policy.update(dets, t):
            stamp = f"t={t:05.1f}s"
            save_alert(db, out, frame, dets, label, hits, args.window, ts=f"{t:06.1f}s")
            alerts.append((stamp, label))
            banner = f"{DISEASE_CUES[label]}  ({hits}/{args.window} frames)"
            banner_until = t + 5
        canvas = render(frame, dets, policy, t=t, fps=fps, mode_line=src.caption, alerts=alerts,
                        banner=banner if t < banner_until else None)
        if writer is None:
            writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        while keyframes and t >= keyframes[0]:
            cv2.imwrite(str(out / "keyframes" / f"t{keyframes.pop(0):05.1f}s.png"), canvas)
    writer.release()
    db.close()
    print(f"[demo] {len(alerts)} alert(s): " + ", ".join(f"{s} {SHORT[l]}" for s, l in alerts))
    print(f"[demo] video: {raw_path}")


if __name__ == "__main__":
    main()
