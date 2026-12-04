"""Demo overlay: draws the live dashboard next to the camera view.

Used by demo.py (simulation or video replay) and by carinae_detect.py --record on the Pi,
so every demo video shows the same thing: boxes, the rolling evidence count per disease
class, and the alert banner with the cue that triggered it.
"""
import cv2
import numpy as np

from carinae_detect import DISEASE_CUES, HEALTHY, annotate

PANEL_W = 340
FONT = cv2.FONT_HERSHEY_SIMPLEX
SHORT = {
    "wssv_white_spot": "White spot (WSSV)",
    "yhv_yellow_head": "Yellow head (YHV)",
    "tsv_red_tail": "Red tail (TSV)",
    "melanized_lesion": "Dark lesion (TSV)",
}


def _text(img, s, xy, scale=0.5, color=(235, 235, 235), thick=1):
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


def render(frame, dets, policy, *, t, fps, mode_line, alerts, banner=None):
    """Return camera view + dashboard panel as one BGR image.

    alerts: list of (time_str, label) newest last. banner: text of a fresh alert or None.
    """
    cam = annotate(frame, dets, mode_line)
    h, w = cam.shape[:2]
    if banner:
        y0 = h - 70
        cv2.rectangle(cam, (0, y0), (w, h), (20, 20, 190), -1)
        _text(cam, "ALERT", (16, y0 + 30), 0.9, (255, 255, 255), 2)
        _text(cam, banner, (16, y0 + 58), 0.65, (255, 255, 255), 1)

    panel = np.full((h, PANEL_W, 3), 28, np.uint8)
    _text(panel, "CARINAE", (20, 40), 0.9, (255, 255, 255), 2)
    _text(panel, "on-device shrimp disease watch", (20, 64), 0.45, (170, 170, 170))
    healthy = sum(d.label == HEALTHY for d in dets)
    signs = sum(d.label in DISEASE_CUES for d in dets)
    _text(panel, f"time {t:6.1f} s    {fps:4.1f} fps", (20, 100), 0.5)
    _text(panel, f"in view: {healthy} healthy, {signs} with signs", (20, 124), 0.5)

    _text(panel, f"Evidence (frames of last {policy.window})", (20, 168), 0.5, (200, 200, 200))
    y = 196
    bar_w = PANEL_W - 40
    for label in DISEASE_CUES:
        hist = policy.history.get(label, [])
        hits = int(sum(hist))
        hot = hits >= policy.min_hits
        _text(panel, f"{SHORT[label]}", (20, y), 0.5)
        _text(panel, f"{hits:2d}/{policy.window}", (PANEL_W - 70, y), 0.5,
              (90, 90, 255) if hot else (235, 235, 235))
        by = y + 10
        cv2.rectangle(panel, (20, by), (20 + bar_w, by + 12), (70, 70, 70), -1)
        fill = int(bar_w * min(hits, policy.window) / policy.window)
        cv2.rectangle(panel, (20, by), (20 + fill, by + 12),
                      (60, 60, 230) if hot else (80, 180, 230), -1)
        tx = 20 + int(bar_w * policy.min_hits / policy.window)
        cv2.line(panel, (tx, by - 4), (tx, by + 16), (255, 255, 255), 2)
        y += 52
    _text(panel, f"white tick = alert threshold ({policy.min_hits})", (20, y - 6), 0.42, (160, 160, 160))

    y += 30
    _text(panel, "Alerts saved", (20, y), 0.5, (200, 200, 200))
    y += 26
    if not alerts:
        _text(panel, "none yet", (20, y), 0.5, (140, 140, 140))
    for when, label in alerts[-4:]:
        _text(panel, f"{when}  {SHORT[label]}", (20, y), 0.5, (120, 120, 255))
        y += 24
    _text(panel, "Runs offline. Evidence image + JSON", (20, h - 40), 0.42, (160, 160, 160))
    _text(panel, "saved for every alert.", (20, h - 22), 0.42, (160, 160, 160))
    return np.hstack([cam, panel])
