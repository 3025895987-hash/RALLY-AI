"""Recover visible balls between TrackNet anchors in 640 x 360 coordinates."""

import itertools
from bisect import bisect_left
from math import dist

import cv2
import numpy as np


def _shots(n, cuts):
    edges = [0, *sorted(set(cuts)), n]
    return itertools.pairwise(edges)


def _residual(raw, i, a, b):
    t = (i - a) / (b - a)
    return dist(raw[i][:2], [x + (y - x) * t for x, y in zip(raw[a][:2], raw[b][:2])])


def suspect(raw, fps, cuts):
    """Reject a short excursion only if the track continues on both sides."""
    bad = set()
    jump = max(30.0, 850 / fps)
    for start, end in _shots(len(raw), cuts):
        seen = [i for i in range(start, end) if raw[i] is not None]
        for j in range(1, len(seen) - 3):
            prev, a, first = seen[j - 1 : j + 2]
            if prev in bad:
                prev = next((seen[k] for k in range(j - 2, -1, -1) if seen[k] not in bad), prev)
            if first in bad or a in bad:
                continue
            left = raw[a][:2]
            if (
                dist(left, raw[first][:2]) < jump * max(1, (first - a) * 0.45)
                or dist(left, raw[prev][:2]) > jump
            ):
                continue
            for k in range(j + 2, min(j + 5, len(seen) - 1)):
                last, b, nxt = seen[k - 1 : k + 2]
                right = raw[b][:2]
                if b - a > 0.46 * fps or last - first > 0.13 * fps:
                    break
                if dist(left, right) < jump and dist(raw[nxt][:2], right) > jump:
                    # The next outlier may start just after a valid point.
                    # Do not swallow that point as part of the excursion.
                    if k == j + 2 and dist(raw[first][:2], right) > jump:
                        bad.add(first)
                    break
                if (
                    dist(raw[last][:2], right) < jump * max(1, (b - last) * 0.45)
                    or dist(raw[nxt][:2], right) > jump
                    or dist(left, right) > 0.82 * jump * (b - a)
                ):
                    continue

                cluster = seen[j + 1 : k]
                if all(_residual(raw, i, a, b) > max(jump, 0.45 * dist(left, right)) for i in cluster):
                    bad.update(cluster)
                    break
    return bad


def _windows(raw, fps, cuts, bad):
    for start, end in _shots(len(raw), cuts):
        anchors = [i for i in range(start, end) if raw[i] is not None and i not in bad]
        for j in range(1, len(anchors) - 2):
            m, a, b, n = anchors[j - 1 : j + 3]
            if not 1 < b - a <= 0.46 * fps or max(a - m, n - b) > 0.15 * fps:
                continue
            left, right = np.array(raw[a][:2]), np.array(raw[b][:2])
            incoming = (left - raw[m][:2]) / (a - m)
            outgoing = (raw[n][:2] - right) / (n - b)
            if (
                max(np.linalg.norm(incoming), np.linalg.norm(outgoing), dist(left, right) / (b - a)) * fps
                > 850
            ):
                continue
            # During a bounce the incoming and outgoing tangents meet below
            # the chord. Keep the search local even when velocities are noisy.
            for i in range(a + 1, b):
                chord = left + (i - a) * (right - left) / (b - a)
                prior = chord.copy()
                before = left + (i - a) * incoming
                after = right + (i - b) * outgoing
                if incoming[1] - outgoing[1] > 2 and abs(incoming[0] - outgoing[0]) < 12:
                    prior[1] = max(chord[1], min(before[1], after[1]))
                yield i, prior


def long_paths(raw, fps, cuts, bad):
    """Propose pixel search windows only. Never fill a long gap from a model."""
    for start, stop in _shots(len(raw), cuts):
        anchors = [i for i in range(start, stop) if raw[i] and i not in bad]
        for m, a, b, n in zip(anchors, anchors[1:], anchors[2:], anchors[3:]):
            if not 0.46 * fps < b - a <= 0.9 * fps or max(a - m, n - b) > 0.16 * fps:
                continue
            # A slow distant ball may disappear as it passes its apex.
            if (
                dist(raw[a][:2], raw[b][:2]) < (b - a) * 120 / fps
                and raw[a][1] <= raw[m][1]
                and raw[n][1] < raw[b][1]
            ):
                yield m, a, b, 0
        # A long false lock on a bright background can make a legitimate
        # lower detection look like an isolated outlier. Test that alternative
        # only if it continues a downward flight before the jump.
        for b in sorted(i for i in bad if start < i < stop):
            previous = anchors[bisect_left(anchors, b - 0.95 * fps) : bisect_left(anchors, b)]
            for j in range(1, len(previous) - 1):
                m, a = previous[j - 1 : j + 1]
                if not (0.4 * fps < b - a <= 0.95 * fps and a - m <= 0.16 * fps and raw[m][1] < raw[a][1]):
                    continue
                if raw[b][1] - raw[a][1] < 75 or dist(raw[a][:2], raw[b][:2]) * fps > 850 * (b - a):
                    continue
                others = previous[j + 1 :]
                if len(others) < 0.25 * fps or max(raw[i][1] for i in others) > raw[a][1] - 30:
                    continue
                if stop - b >= 4:
                    yield m, a, b, min(round(0.16 * fps), stop - b - 2)
                break


def _expanded(raw, paths):
    for m, a, b, tail in paths:
        left, right = np.array(raw[a][:2]), np.array(raw[b][:2])
        dy = (left[1] - raw[m][1]) / (a - m)
        for i in range(a + 1, b + 1 + tail):
            t = (i - a) / (b - a)
            prior = left + t * (right - left)
            # Constrain the image search with a quadratic, not a line
            # through a flight with visibly changing vertical velocity.
            prior[1] = (
                left[1] + dy * (i - a) + t * t * (right[1] - left[1] - dy * (b - a)) if i <= b else right[1]
            )
            yield i, prior


def _locate(prev, frame, after, prior, *, warm=False):
    h, w = frame.shape[:2]
    sx, sy = w / 640, h / 360
    x, y = prior
    x0, x1 = max(0, int((x - 9) * sx)), min(w, int((x + 9) * sx) + 1)
    y0, y1 = max(0, int((y - 10) * sy)), min(h, int((y + 10) * sy) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    crop = np.s_[y0:y1, x0:x1]
    b, g, r = cv2.split(frame[crop].astype(np.float32))
    bg = np.maximum(prev[crop], after[crop]).astype(np.float32)
    motion = 0.65 * (g - bg[..., 1]) + 0.35 * (r - bg[..., 2])
    yellow = np.minimum(g - b, g - r + 28)
    signal = cv2.GaussianBlur(motion, (3, 3), 0.8)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    delta = ((xx + 0.5) / sx - 0.5 - x) ** 2 + ((yy + 0.5) / sy - 0.5 - y) ** 2
    # Prefer a compact moving highlight, especially a yellow-green one.
    # Yellow-green chroma survives some racket and sideline overlaps even
    # when the ball is dimmer than the line it crosses.
    moving = np.minimum(
        np.max(cv2.absdiff(frame[crop], prev[crop]), axis=2),
        np.max(cv2.absdiff(frame[crop], after[crop]), axis=2),
    )
    green = np.where((g >= 170) & (yellow >= 20) & (moving >= 15), yellow, 0)
    score = np.where((signal >= 9) & (g + 10 >= r), np.minimum(signal, 44), 0)
    score *= np.exp(-delta / 25)
    score = np.maximum(score, 4 * green * np.exp(-delta / 74))
    if warm:
        # Clay-court footage can have a strong orange cast.
        light = (r > 185) & (g > 125) & (g - b > 25) & (signal > 14)
        score = np.maximum(score, np.where(light, signal * np.exp(-delta / 80), 0))
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    if score[iy, ix] >= 11:
        # The brightest pixel is often on the rim after video compression.
        radius = ((xx - x0 - ix) / sx) ** 2 + ((yy - y0 - iy) / sy) ** 2
        local = np.where((radius <= 9) & (score >= score[iy, ix] * 0.25), score, 0)
        total = local.sum()
        return [
            float(((xx + 0.5) * local).sum() / total / sx - 0.5),
            float(((yy + 0.5) * local).sum() / total / sy - 0.5),
        ]


def recover(video, raw, fps, cuts, *, bad=None, paths=None):
    """Read frames sequentially, keeping only the three needed for motion."""
    if bad is None:
        bad = suspect(raw, fps, cuts)
    if paths is None:
        paths = long_paths(raw, fps, cuts, bad)
    requests = dict(_windows(raw, fps, cuts, bad))
    expanded = dict(_expanded(raw, paths))
    requests.update(expanded)
    if not requests:
        return {}
    wanted = {k for i in requests for k in (i - 1, i, i + 1)}
    cap = cv2.VideoCapture(str(video))
    frames = {}
    points = {}
    try:
        for i in range(max(wanted) + 1):
            if not cap.grab():
                break
            if i in wanted:
                ok, img = cap.retrieve()
                if ok:
                    frames[i] = img
            if i - 1 in requests and len(frames) == 3:
                xy = _locate(
                    frames[i - 2], frames[i - 1], frames[i], requests[i - 1], warm=i - 1 in expanded
                )
                if xy is not None:
                    points[i - 1] = xy
            frames.pop(i - 2, None)
    finally:
        cap.release()
    return points
