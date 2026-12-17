"""Fuse ball tracks and racket contacts independently in each camera shot."""
from math import isclose

import numpy as np

from benchmark.racket_merge import margin
from benchmark.racket_merge.continuity import faces


def _outgoing(points, i, center, bounce, fps):
    """Does a short, unobserved launch lead into the measured flight?"""
    first = next((j for j in range(bounce["frame"]) if points[j] is not None), None)
    if first is None or not 0 < first - i <= .25 * fps:
        return False
    end = first + max(2, round(.10 * fps))
    if end >= bounce["frame"] or any(p is None for p in points[first:end + 1]):
        return False
    launch = (np.asarray(points[first][:2]) - center) / (first - i)
    flight = (np.asarray(points[end][:2]) - points[first][:2]) / (end - first)
    landing = np.asarray(bounce["image_xy"]) - center
    speed = np.linalg.norm(launch)
    # Allow for perspective acceleration, but reject slow drift and a
    # direction change between the proposed contact and the first ball track.
    return (4 < speed * fps / 30 < 48 and
            .45 < np.linalg.norm(flight) / speed < 2 and
            flight @ launch > .94 * speed * np.linalg.norm(flight) and
            landing @ launch > .85 * speed * np.linalg.norm(landing))


def _opening_serve(events, points, rackets, tracks, fps):
    """Look for a baseline overhead followed by a diagonal service-box bounce."""
    if not events:
        return
    hit = events[0] if events[0]["kind"] == "hit" else None
    if hit and (len(events) < 2 or hit["frame"] > .4 * fps):
        return
    bounce = events[1] if hit else events[0]
    uv = bounce.get("court_uv")
    if (bounce["kind"] != "bounce" or not uv or not 0 <= uv[0] <= 1
            or not events[0].get("image_xy")):
        return
    # Service lines are 6.4 m from the net. Leave a small margin for
    # camera calibration and contact timing, never infer from deep rallies.
    if not .03 < abs(uv[1] - .5) < .30:
        return
    side = "far" if uv[1] > .5 else "near"
    if hit and hit["side"] != side:
        return
    for i in range(min(bounce["frame"], len(tracks), int(.4 * fps) + 1)):
        if not .25 <= (bounce["frame"] - i) / fps <= .8:
            continue
        if hit and abs(i - hit["frame"]) > .05 * fps:
            continue
        player = tracks[i].get(side)
        if not player:
            continue
        x, y, _, h, u, v = player
        if abs(v - (0 if side == "far" else 1)) > .12 or (u - .5) * (uv[0] - .5) >= 0:
            continue
        for _, face, handle, _ in faces(rackets, i):
            center = face.mean(axis=0)
            if (abs(center[0] - x) > .55 * h or center[1] > y - .55 * h
                    or handle[1] < center[1] + .12 * h):
                continue
            if hit:
                if np.linalg.norm(center - hit["image_xy"]) < .4 * h:
                    hit["stroke"] = "serve"
                    return
                continue
            # An elevated but stationary racket is insufficient to infer a
            # missing contact. Require a visible upswing by the same player.
            rising = any(abs(old[:, 0].mean() - x) < .65 * h
                         and .15 * h < old[:, 1].mean() - center[1] < h
                         for j in range(max(0, i - max(1, round(.10 * fps))), i)
                         for _, old, _, _ in faces(rackets, j))
            if rising and _outgoing(points, i, center, bounce, fps):
                events.insert(0, dict(id=f"serve-{i}", kind="hit", frame=i, side=side,
                                      time_s=round(i / fps, 3), image_xy=center.round(3).tolist(),
                                      stroke="serve", estimated=True))
                return


def _restore(event, start, fps):
    """Keep detector IDs stable. Generated IDs encode a frame in the local clip."""
    if not start:
        return event
    frame = start + event["frame"]
    key = event["id"]
    prefix, _, local = key.partition("-")
    if prefix in ("face", "flight", "gap", "serve"):
        _, separator, proposal = local.partition("-")
        key = f"{prefix}-{frame}{separator}{proposal}"
    # Gap estimates are made halfway between two consecutive frames.
    time_s = round((frame - .5 if prefix == "gap" else frame) / fps, 3)
    return dict(event, id=key, frame=frame, time_s=time_s)


def refine(result, pose, cuts):
    """Return events in playback coordinates. Cuts mark the first frame of a new shot."""
    fps = result["fps"]
    positions = result["positions"]
    count = len(positions)
    if len(pose["frames"]) != count or not isclose(pose["fps"], fps, rel_tol=1e-5):
        raise ValueError("Racket and ball data do not align")
    bounds = [0, *sorted({i for i in cuts if 0 < i < count}), count]
    moving = result.get("court_frames") or {}
    tracks = result.get("_tracks") or []
    events = []
    for start, end in zip(bounds, bounds[1:]):
        # Isolate all merger windows, including near-side gap extrapolation and
        # the 0.7 s duplicate filter. Do not interpolate a court through a cut.
        local = [dict(e, frame=e["frame"] - start, time_s=round((e["frame"] - start) / fps, 3))
                 for e in result["events"] if start <= e["frame"] < end]
        geometry = {str(int(i) - start): xy for i, xy in moving.items() if start <= int(i) < end}
        clip = dict(fps=fps, events=local, court_frames=geometry, corners=result.get("corners"))
        rackets = dict(pose, frames=pose["frames"][start:end])
        points = positions[start:end]
        detected, _ = margin.replay(clip, points, rackets, 6, check_before_group=True)
        if tracks:
            _opening_serve(detected, points, rackets, tracks[start:end], fps)
        events.extend(_restore(e, start, fps) for e in detected)
    return events
