"""Tests for the alert logic and output parsing (no camera needed): python3 -m pytest -q"""
import numpy as np

from carinae_detect import AlertPolicy, Detection, parse_outputs


def frames(policy, pattern, label="wssv_white_spot"):
    fired = []
    for i, seen in enumerate(pattern):
        dets = [Detection(label, 0.9, (0, 0, 10, 10))] if seen else []
        fired += policy.update(dets, now=float(i))
    return fired


def test_single_frame_does_not_alert():
    assert frames(AlertPolicy(window=30, min_hits=12), [1] + [0] * 40) == []


def test_persistent_sign_alerts_once_then_cools_down():
    fired = frames(AlertPolicy(window=30, min_hits=12, cooldown_s=600), [1] * 60)
    assert fired == [("wssv_white_spot", 12)]


def test_healthy_never_alerts():
    assert frames(AlertPolicy(window=10, min_hits=1), [1] * 20, label="healthy_shrimp") == []


def test_parse_outputs_threshold_normalization_and_order():
    boxes = np.array([[[64, 128, 320, 640], [0, 0, 64, 64]]], dtype=float)  # x0,y0,x1,y1 at 640 px
    scores = np.array([[0.8, 0.2]])
    classes = np.array([[1, 0]])
    out = parse_outputs([boxes, scores, classes], (640, 640), 0.45,
                        ["healthy_shrimp", "wssv_white_spot"], True, True)
    assert len(out) == 1
    label, score, box = out[0]
    assert label == "wssv_white_spot" and abs(score - 0.8) < 1e-9
    assert np.allclose(box, (0.2, 0.1, 1.0, 0.5))  # y0,x0,y1,x1 normalized


def test_simulated_demo_alerts_on_lingering_signs_only(tmp_path):
    """The scripted demo: glare and a 1-second red-tail pass must not alert; WSSV and YHV must."""
    import sys
    pytest = __import__("pytest")
    pytest.importorskip("cv2")
    import demo
    sys.argv = ["demo.py", "--source", "sim", "--out", str(tmp_path), "--keyframes", ""]
    demo.main()
    alerts = sorted(p.stem.split("_", 1)[1] for p in (tmp_path / "alerts").glob("*.json"))
    assert alerts == ["wssv_white_spot", "yhv_yellow_head"]
