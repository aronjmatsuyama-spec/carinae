#!/usr/bin/env python3
"""Carinae: on-device shrimp disease detection for Raspberry Pi 5 + AI Camera (IMX500).

The neural network runs on the IMX500 sensor. This script reads its detections,
decides when a disease sign is persistent enough to alert on, and saves every
alert with an annotated image (the "why") and a JSON record. No network needed.

Run:  python3 carinae_detect.py --model models/network.rpk --labels models/labels.txt
"""
import argparse
import json
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Classes that count as disease signs, with the cue shown to the farmer.
DISEASE_CUES = {
    "wssv_white_spot": "White spots on shell: possible White Spot Syndrome",
    "yhv_yellow_head": "Yellow, swollen head region: possible Yellow Head Disease",
    "tsv_red_tail": "Red tail fan: possible Taura Syndrome",
    "melanized_lesion": "Dark shell lesions: possible Taura Syndrome (recovery phase)",
}
HEALTHY = "healthy_shrimp"


@dataclass
class Detection:
    label: str
    score: float
    box: tuple  # (x, y, w, h) in pixels of the saved frame


@dataclass
class AlertPolicy:
    """Alert only when a sign shows up in `min_hits` of the last `window` frames.

    One frame can be glare or a leaf; a sign that persists is worth a farmer's time.
    """
    window: int = 30
    min_hits: int = 12
    cooldown_s: float = 600.0
    history: dict = field(default_factory=dict)
    last_alert: dict = field(default_factory=dict)

    def update(self, detections, now):
        seen = {d.label for d in detections if d.label in DISEASE_CUES}
        fired = []
        for label in DISEASE_CUES:
            hist = self.history.setdefault(label, deque(maxlen=self.window))
            hist.append(label in seen)
            recent = now - self.last_alert.get(label, -1e9) < self.cooldown_s
            if sum(hist) >= self.min_hits and not recent:
                self.last_alert[label] = now
                fired.append((label, sum(hist)))
        return fired


def parse_outputs(np_outputs, input_hw, threshold, labels, bbox_normalization, bbox_order_xy):
    """Turn raw IMX500 tensors (boxes, scores, classes) into (label, score, raw_box)."""
    if np_outputs is None:
        return []
    boxes, scores, classes = np_outputs[0][0], np_outputs[1][0], np_outputs[2][0]
    if bbox_normalization:
        boxes = boxes / input_hw[0]
    if bbox_order_xy:  # Ultralytics exports x0,y0,x1,y1; picamera2 expects y0,x0,y1,x1
        boxes = boxes[:, [1, 0, 3, 2]]
    out = []
    for box, score, cls in zip(boxes, scores, classes):
        if score < threshold:
            continue
        idx = int(cls)
        label = labels[idx] if 0 <= idx < len(labels) else f"class_{idx}"
        out.append((label, float(score), tuple(float(v) for v in box)))
    return out


def annotate(frame, detections, title):
    import cv2
    img = frame.copy()
    for d in detections:
        x, y, w, h = (int(v) for v in d.box)
        sick = d.label in DISEASE_CUES
        color = (0, 0, 255) if sick else (0, 200, 0)  # BGR: red = sign, green = healthy
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, f"{d.label} {d.score:.2f}", (x, max(y - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def open_db(path):
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS alerts (
        ts TEXT, label TEXT, hits INTEGER, window INTEGER, max_score REAL,
        shrimp_in_view INTEGER, image TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS stats (
        ts TEXT, fps REAL, dnn_ms REAL, detections INTEGER)""")
    return db


def make_indicator(pin):
    """Optional LED or buzzer on a GPIO pin; silently skipped if gpiozero is absent."""
    if pin is None:
        return None
    try:
        from gpiozero import LED
        return LED(pin)
    except Exception as exc:  # noqa: BLE001
        print(f"[carinae] GPIO indicator disabled: {exc}")
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="network.rpk from imx500-package")
    ap.add_argument("--labels", required=True, help="labels.txt, one class per line")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--window", type=int, default=30, help="frames in the rolling window")
    ap.add_argument("--min-hits", type=int, default=12, help="frames with a sign needed to alert")
    ap.add_argument("--cooldown", type=float, default=600, help="seconds between alerts per class")
    ap.add_argument("--out", default="carinae_data", help="folder for alerts, db and snapshots")
    ap.add_argument("--fps", type=float, default=None, help="override inference frame rate")
    ap.add_argument("--size", default="1280x720", help="saved image size WxH")
    ap.add_argument("--no-bbox-normalization", action="store_true")
    ap.add_argument("--bbox-order-yx", action="store_true", help="model emits y0,x0,y1,x1")
    ap.add_argument("--gpio-pin", type=int, default=None, help="LED/buzzer pin, e.g. 17")
    ap.add_argument("--benchmark", type=float, default=0, help="run N seconds, print stats, exit")
    ap.add_argument("--stats-every", type=float, default=60, help="seconds between stats rows")
    ap.add_argument("--record", default=None, help="save a demo video with dashboard, e.g. demo.mp4")
    args = ap.parse_args()

    import cv2
    from picamera2 import Picamera2
    from picamera2.devices import IMX500
    from picamera2.devices.imx500 import NetworkIntrinsics

    out = Path(args.out)
    (out / "alerts").mkdir(parents=True, exist_ok=True)
    db = open_db(out / "carinae.db")
    labels = [l.strip() for l in Path(args.labels).read_text().splitlines() if l.strip()]
    indicator = make_indicator(args.gpio_pin)
    policy = AlertPolicy(args.window, args.min_hits, args.cooldown)

    imx500 = IMX500(args.model)  # must be created before Picamera2
    intrinsics = imx500.network_intrinsics or NetworkIntrinsics()
    intrinsics.task = "object detection"
    intrinsics.labels = labels
    intrinsics.update_with_defaults()
    fps = args.fps or intrinsics.inference_rate or 10
    w, h = (int(v) for v in args.size.split("x"))

    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (w, h)},  # RGB888 arrays are B,G,R order: OpenCV-ready
        controls={"FrameRate": fps}, buffer_count=12)
    print("[carinae] loading network firmware onto the camera (first run can take a minute)")
    imx500.show_network_fw_progress_bar()
    picam2.start(config, show_preview=False)
    input_hw = imx500.get_input_size()[::-1]  # (h, w)

    t0 = last_stats = time.monotonic()
    frames, frames_since, dnn_ms = 0, 0, []
    writer, alerts, banner, banner_until = None, [], None, -1.0
    if args.record:
        from overlay import render
    print(f"[carinae] running at {fps} fps, threshold {args.threshold}, "
          f"alert on {args.min_hits}/{args.window} frames")
    try:
        while True:
            request = picam2.capture_request()  # frame + its own inference result, in sync
            try:
                metadata = request.get_metadata()
                raw = parse_outputs(imx500.get_outputs(metadata, add_batch=True), input_hw,
                                    args.threshold, labels,
                                    not args.no_bbox_normalization, not args.bbox_order_yx)
                dets = [Detection(lbl, sc, imx500.convert_inference_coords(b, metadata, picam2))
                        for lbl, sc, b in raw]
                try:
                    dnn_ms.append(float(imx500.get_kpi_info(metadata)[0]))
                except Exception:  # noqa: BLE001  KPI info is optional
                    pass
                now = time.monotonic()
                fired = policy.update(dets, now)
                frame = request.make_array("main") if (fired or args.record) else None
                for label, hits in fired:
                    save_alert(db, out, frame, dets, label, hits, args.window)
                    alerts.append((datetime.now().strftime("%H:%M:%S"), label))
                    banner, banner_until = f"{DISEASE_CUES[label]}  ({hits}/{args.window} frames)", now + 5
                if fired and indicator:
                    indicator.blink(on_time=0.5, off_time=0.5, n=10, background=True)
                if args.record:
                    canvas = render(frame, dets, policy, t=now - t0,
                                    fps=frames / max(now - t0, 1e-6), mode_line="LIVE: Pi 5 + AI Camera",
                                    alerts=alerts, banner=banner if now < banner_until else None)
                    if writer is None:
                        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (canvas.shape[1], canvas.shape[0]))
                    writer.write(canvas)
            finally:
                request.release()

            frames += 1
            frames_since += 1
            if now - last_stats >= args.stats_every:
                write_stats(db, frames_since / (now - last_stats), dnn_ms, len(dets))
                frames_since, dnn_ms, last_stats = 0, [], now
            if args.benchmark and now - t0 >= args.benchmark:
                elapsed = now - t0
                print(f"[carinae] benchmark: {frames} frames in {elapsed:.1f} s = "
                      f"{frames / elapsed:.2f} fps; mean on-sensor DNN time "
                      f"{np.mean(dnn_ms) if dnn_ms else float('nan'):.1f} ms")
                break
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()
        if writer is not None:
            writer.release()
            print(f"[carinae] demo video saved: {args.record}")
        db.close()


def save_alert(db, out, frame, dets, label, hits, window, ts=None):
    import cv2
    ts = ts or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cue = DISEASE_CUES[label]
    img = annotate(frame, dets, f"ALERT {cue} ({hits}/{window} frames)")
    img_path = out / "alerts" / f"{ts}_{label}.jpg"
    cv2.imwrite(str(img_path), img)
    signs = [d for d in dets if d.label == label]
    record = {
        "time": ts,
        "label": label,
        "explanation": cue,
        "frames_with_sign": hits,
        "window_frames": window,
        "max_confidence": max((d.score for d in signs), default=0.0),
        "boxes": [{"box_xywh": [int(v) for v in d.box], "score": round(d.score, 3)} for d in signs],
        "shrimp_in_view": len(dets),
        "healthy_in_view": sum(d.label == HEALTHY for d in dets),
        "image": img_path.name,
    }
    img_path.with_suffix(".json").write_text(json.dumps(record, indent=2))
    db.execute("INSERT INTO alerts VALUES (?,?,?,?,?,?,?)",
               (ts, label, hits, window, record["max_confidence"], len(dets), img_path.name))
    db.commit()
    print(f"[carinae] ALERT {ts}: {cue} | {hits}/{window} frames | saved {img_path.name}")


def write_stats(db, fps, dnn_ms, n_dets):
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    mean_dnn = float(np.mean(dnn_ms)) if dnn_ms else None
    db.execute("INSERT INTO stats VALUES (?,?,?,?)", (ts, fps, mean_dnn, n_dets))
    db.commit()


if __name__ == "__main__":
    main()
