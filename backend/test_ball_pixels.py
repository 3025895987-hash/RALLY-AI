"""Pixel recovery uses image evidence and respects shot boundaries."""

import copy
from math import dist

import cv2
import numpy as np


def test_blurred_track_gap_and_short_false_detection(tmp_path):
    from backend.ball_pixels import recover, suspect

    points = [[140 + 7 * i, 210 - (8 - i) * 12 if i <= 8 else 210 - (i - 8) * 5] for i in range(19)]
    raw = [None if 5 <= i <= 11 else p[:] for i, p in enumerate(points)]
    raw[14:16] = [[26, 30, 7], [27, 31, 23]]
    saved = copy.deepcopy(raw)
    file = tmp_path / "sample.avi"
    for visible in (True, False):
        out = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 360))
        try:
            for i, p in enumerate(points):
                img = np.full((360, 640, 3), (151, 100, 75), np.uint8)
                cv2.line(img, (194, 0), (194, 359), (255, 255, 255), 1)
                if visible:
                    cv2.circle(img, tuple(p), 3, (40, 245, 212), -1)
                out.write(img)
        finally:
            out.release()
        found = recover(file, raw, 25, [])
        assert raw == saved
        if visible:
            for i in (6, 8, 10, 14, 15):
                assert i in found and dist(found[i], points[i]) < 2
            assert not any(5 <= i <= 11 for i in recover(file, raw, 25, [8]))
        else:
            assert not found
    assert suspect(raw, 25, []) == {14, 15}
    assert not suspect(raw, 25, [14, 16])


def test_motion_can_recover_the_real_ball_below_a_background_lock(tmp_path):
    from backend import rebounds

    fps = 25
    # TrackNet jumps off court for most of the approach. The only true
    # observation in that stretch looks like a spike on the false track.
    points = [[352 - 7 * i, round(94 + 4 * i + 0.3 * i * i)] for i in range(19)]
    points.extend([[352 - 7 * i, points[18][1] + 2 * (i - 18)] for i in range(19, 26)])
    raw = [p[:] if i <= 3 or i == 18 else [500 + i, 30] for i, p in enumerate(points)]
    saved = copy.deepcopy(raw)
    for visible in (False, True):
        path = tmp_path / "lock.avi"
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 360))
        try:
            for p in points:
                frame = np.full((360, 640, 3), (55, 110, 60), np.uint8)
                if visible:
                    cv2.circle(frame, tuple(p), 3, (30, 247, 207), -1)
                out.write(frame)
        finally:
            out.release()
        r = {
            "fps": fps,
            "positions": copy.deepcopy(raw),
            "_cuts": [],
            "_tracks": [{} for _ in raw],
            "corners": [[30, 50], [570, 50], [570, 300], [30, 300]],
        }
        drops = rebounds.repair(r, raw, path)
        assert saved == raw
        if visible:
            assert len(drops) == 1 and abs(drops[0]["frame"] - 18) <= 1
            assert dist(r["positions"][12], points[12]) < 3
        else:
            assert not drops


def test_slow_apex_needs_pixels_on_both_sides_of_impact(tmp_path):
    from backend import rebounds

    points = [
        [340, round(75 + 0.14 * (i - 12) ** 2)] if i <= 24 else [340, 95 - 3 * (i - 24)] for i in range(32)
    ]
    raw = [None if 5 <= i <= 24 else p[:] for i, p in enumerate(points)]
    r = {
        "fps": 30,
        "positions": copy.deepcopy(raw),
        "_cuts": [],
        "_tracks": [{} for _ in raw],
        "corners": [[80, 80], [540, 80], [540, 300], [80, 300]],
    }
    assert not rebounds.repair(copy.deepcopy(r), raw, None)
    path = tmp_path / "clay.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    try:
        for p in points:
            frame = np.full((360, 640, 3), (45, 80, 145), np.uint8)
            cv2.circle(frame, tuple(p), 2, (70, 190, 252), -1)
            out.write(frame)
    finally:
        out.release()
    drops = rebounds.repair(r, raw, path)
    assert len(drops) == 1 and abs(drops[0]["frame"] - 24) <= 1
