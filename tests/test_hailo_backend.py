"""Tests for the UGen300 backend that run without Hailo hardware."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boxwitness.hailo_backend import letterbox, parse_nms_by_class, to_frame_xyxy  # noqa: E402


def test_letterbox_keeps_aspect_and_pads():
    frame = np.zeros((720, 1280, 3), np.uint8)
    img, scale, px, py = letterbox(frame, (640, 640))
    assert img.shape == (640, 640, 3) and img.dtype == np.uint8
    assert scale == pytest.approx(0.5)
    assert (px, py) == (0, 140)          # 1280x720 -> 640x360, 140 px grey bars top/bottom


def test_box_maps_back_to_camera_pixels():
    # A box covering the middle of the 640x360 image area inside the letterbox.
    y0, x0, y1, x1 = (140 + 90) / 640, 160 / 640, (140 + 270) / 640, 480 / 640
    box = to_frame_xyxy(y0, x0, y1, x1, (640, 640), 0.5, 0, 140, (720, 1280, 3))
    assert box == pytest.approx((320, 180, 960, 540))


def test_parse_per_class_list():
    raw = [np.zeros((0, 5), np.float32) for _ in range(80)]
    raw[39] = np.array([[0.1, 0.2, 0.3, 0.4, 0.9]], np.float32)   # bottle
    raw[41] = np.array([[0.5, 0.5, 0.6, 0.6, 0.7]], np.float32)   # cup
    out = parse_nms_by_class(raw)
    assert [(c, round(s, 2)) for c, s, *_ in out] == [(39, 0.9), (41, 0.7)]


def test_parse_batched_per_class_list():
    raw = [[np.zeros((0, 5)) for _ in range(80)]]
    raw[0][0] = np.array([[0.1, 0.1, 0.2, 0.2, 0.8]])
    assert parse_nms_by_class(raw)[0][0] == 0


def test_parse_flat_buffer():
    parts = []
    for c in range(80):
        if c == 39:
            parts += [2, 0.1, 0.2, 0.3, 0.4, 0.9, 0.5, 0.5, 0.6, 0.6, 0.6]
        else:
            parts += [0]
    flat = np.array(parts + [0] * 100, np.float32)          # trailing unused space
    out = parse_nms_by_class(flat)
    assert len(out) == 2 and all(c == 39 for c, *_ in out)


def test_parse_flat_buffer_rejects_garbage():
    with pytest.raises(ValueError):
        parse_nms_by_class(np.full(1000, 0.37, np.float32))


def test_bytetrack_wrapper_keeps_id_for_moving_box():
    pytest.importorskip("ultralytics")
    from boxwitness.hailo_backend import ByteTrackWrapper
    tr = ByteTrackWrapper()
    ids = set()
    for i in range(10):
        x = 100 + 5 * i
        tracks = tr.update([[x, 100, x + 80, 200, 0.9, 39]], (720, 1280, 3))
        if len(tracks):
            ids.add(int(tracks[0][4]))
    assert len(ids) == 1


def test_simple_tracker_keeps_id_and_ignores_weak_new_boxes():
    from boxwitness.hailo_backend import SimpleTracker
    tr = SimpleTracker()
    ids = set()
    for i in range(10):
        x = 100 + 5 * i
        rows = tr.update([[x, 100, x + 80, 200, 0.9, 39], [900, 100, 950, 150, 0.3, 41]])
        assert len(rows) == 1                       # weak unmatched cup never starts a track
        ids.add(int(rows[0][4]))
    assert ids == {1}


def test_simple_tracker_keeps_id_through_a_weak_frame():
    from boxwitness.hailo_backend import SimpleTracker
    tr = SimpleTracker()
    a = tr.update([[100, 100, 180, 200, 0.9, 39]])
    b = tr.update([[104, 100, 184, 200, 0.3, 39]])  # occluded: low score, still matched
    assert int(a[0][4]) == int(b[0][4])


def test_agnostic_nms_keeps_one_label_per_object():
    from boxwitness.hailo_backend import agnostic_nms
    rows = [[100, 100, 200, 200, 0.41, 41],      # cup
            [102, 101, 199, 202, 0.26, 75],      # vase, same mug
            [400, 100, 450, 300, 0.80, 39]]      # bottle elsewhere
    kept = agnostic_nms(rows)
    assert sorted(int(c) for c in kept[:, 5]) == [39, 41]
