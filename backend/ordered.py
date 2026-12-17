"""Map five racket landmarks into the 640 × 360 tracking coordinates."""
import math

from benchmark.racket_open.contact import NAMES


def with_overlay(result, pose):
    """Send only the five points per racket, in the existing ball overlay coordinates."""
    if (pose["names"] != NAMES or len(pose["frames"]) != len(result["positions"])
            or not math.isclose(pose["fps"], result["fps"], rel_tol=1e-5)):
        raise ValueError("球拍与球路时间不一致，请重新分析。")
    sx, sy = 640 / pose["width"], 360 / pose["height"]
    frames = {}
    for i, boxes in enumerate(pose["frames"]):
        if boxes:
            frames[str(i)] = [
                [[round(x * sx, 2), round(y * sy, 2)] for x, y, _ in box["points"]]
                for box in boxes if len(box["points"]) == len(NAMES)
            ]
    return dict(result, racket_frames=frames)
