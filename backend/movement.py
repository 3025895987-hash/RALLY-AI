"""Estimate singles movement on the calibrated ground plane, one track per side."""
from math import dist

import numpy as np


_WIDTH = 8.23
_LENGTH = 23.77
_SIDES = ("near", "far")


def _candidates(boxes, plane, court):
    candidates = {side: [] for side in _SIDES}
    for x, y, width, height, confidence in boxes:
        # A clipped box often belongs to a spectator in the foreground.
        foot = y + height / 2
        if (confidence < .29 or foot >= 357 or x - width / 2 <= 1 or x + width / 2 >= 639):
            continue
        u, v = court((x, foot), plane)
        if not (-.45 < u < 1.45 and -.28 < v < 1.28):
            continue
        side = "near" if v >= .5 else "far"
        point = (float(u) * _WIDTH, float(v) * _LENGTH)
        # Players can chase balls well beyond the lines. Prefer someone closer
        # to the court when acquiring a track, without clipping the path there.
        outside = max(0, -point[0], point[0] - _WIDTH, -point[1] - 3, point[1] - _LENGTH - 3)
        score = confidence + .002 * height - .18 * outside
        candidates[side].append((point, score))
    return candidates


def _append(segments, i, choices, fps, cut):
    if not choices:
        return
    if segments and segments[-1][-1][0] >= cut and i - segments[-1][-1][0] <= max(1, .25 * fps):
        last, origin = segments[-1][-1]
        # Restrict abrupt identity changes but allow for noisy box edges.
        limit = .45 + 9.5 * (i - last) / fps
        nearby = [(point, score - dist(point, origin)) for point, score in choices
                  if dist(point, origin) <= limit]
        if not nearby:
            return
        choices = nearby
    else:
        segments.append([])
    segments[-1].append((i, max(choices, key=lambda choice: choice[1])[0]))


def _smooth(segment, fps):
    # Local linear regression keeps steady movement intact even at the two
    # endpoints. Use timestamps, not sample count, around missed detections.
    frames = np.array([i for i, _ in segment])
    xy = np.array([point for _, point in segment])
    radius = max(1, fps * .15)
    left = right = 0
    for i, raw in segment:
        while frames[left] < i - radius:
            left += 1
        while right < len(segment) and frames[right] <= i + radius:
            right += 1
        if right - left < 3:
            # At low frame rates even the first and last position need three
            # samples to suppress back-and-forth jitter in otherwise still clips.
            if radius < 2 and i in (frames[0], frames[-1]):
                edge = slice(0, 3) if i == frames[0] else slice(-3, None)
                yield i, np.polyfit(frames[edge] - i, xy[edge], 1)[1]
                continue
            yield i, raw
            continue
        times = frames[left:right] - i
        yield i, np.polyfit(times, xy[left:right], 1)[1]


def _activity(first, stop, ticks, fps):
    # Count the union of 1.5 s windows centred on observed steps or hits.
    # This includes short split steps and excludes extended waits between points.
    radius = round(.75 * fps)
    end = first
    total = 0
    for i in sorted(ticks):
        start = max(end, i - radius)
        end = min(stop, i + radius + 1)
        total += max(0, end - start)
    return total


def _summary(segments, fps, count, hits):
    distance = 0.
    tracked = active = 0
    for segment in segments:
        first, stop = segment[0][0], segment[-1][0] + 1
        span = stop - first
        if len(segment) < 3 or span < .35 * fps or len(segment) < .5 * span:
            continue
        tracked += span
        ticks = [i for i in hits if first <= i < stop]
        smooth = _smooth(segment, fps)
        _, origin = next(smooth)
        path = [origin]
        for i, point in smooth:
            step = dist(origin, point)
            # Accumulate displacement from the last committed point, so slow
            # motion adds up while small oscillations around one spot do not.
            if step >= .30:
                path.append(point)
                ticks.append(i)
                origin = point
            elif len(path) > 1 and dist(path[-2], point) > dist(path[-2], path[-1]):
                # Keep the tip of a turn or the end of a slow step, without
                # resetting the 30 cm threshold on every tiny displacement.
                path[-1] = point
        distance += sum(dist(a, b) for a, b in zip(path, path[1:]))
        active += _activity(first, stop, ticks, fps)
    if not tracked or tracked < max(.30 * count, min(fps, .60 * count)):
        return None
    return round(distance, 1), round(tracked / fps, 3), round(active / fps, 3)


def measure(frames, fps, projection, moving, *, on_progress=None, hits=(), tracks=None, cuts=None,
            detections=None):
    """Run in the model worker with an automatic or manual calibration.

    Distances are metres. Durations cover reliable segments only, including
    their last frames. A missing side has insufficient evidence even for zero.
    """
    import cv2
    import rally_check as rc

    net = cv2.dnn.readNetFromONNX("yolov8n.onnx") if detections is None else None
    paths = {side: [] for side in _SIDES}
    previous = preview = None
    cut = 0
    for i, frame in enumerate(frames):
        if cuts is not None:
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            if preview is not None and np.mean(cv2.absdiff(preview, small)) > 20:
                cut = i
                cuts.append(i)
            preview = small
        if moving:
            corners = np.array(moving[str(i)])
            if previous is not None and np.max(abs(previous - corners)) > 13:
                # Same discontinuity as backend.court. Never join across a cut.
                cut = i
            previous = corners
        plane = projection(i) if callable(projection) else projection
        boxes = rc.people(net, frame, plane) if detections is None else detections[i]
        choices = _candidates(boxes, plane, rc.court)
        if tracks is not None:
            tracks.append({})
        for side in _SIDES:
            _append(paths[side], i, choices[side], fps, cut)
            if tracks is not None and paths[side] and paths[side][-1][-1][0] == i:
                x, y = paths[side][-1][-1][1]
                uv = [x / _WIDTH, y / _LENGTH]
                box = min(boxes, key=lambda b: dist(rc.court((b[0], b[1]+b[3]/2), plane), uv))
                tracks[-1][side] = [round(v, 4) for v in (*box[:4], *uv)]
        if on_progress:
            on_progress(i + 1)

    result = {"distance": {}, "tracked_seconds": {}, "active_seconds": {}}
    for side in _SIDES:
        times = [e["frame"] for e in hits if e["kind"] == "hit" and e.get("side") == side]
        summary = _summary(paths[side], fps, len(frames), times)
        if summary is not None:
            result["distance"][side], result["tracked_seconds"][side], result["active_seconds"][side] = summary
    if tracks is not None:
        result['_paths'] = paths
    return result
