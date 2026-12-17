"""Recover ball flights from observations on either side of a tracking failure.

Coordinates are in the 640x360 tracker plane. Never treat the replay's linear
interpolation as evidence of a velocity change.
"""

import itertools
from math import dist

import numpy as np

from benchmark.racket_merge.flight import _plane_point

from . import ball_pixels


def _ray(points, indices, fps):
    """Fit a local velocity, stopping at the next impulse (often a return)."""
    near = indices[0]
    used = [near]
    v = None
    for j in indices[1:]:
        if abs(near - j) > max(5, 0.24 * fps):
            break
        if v is not None:
            pred = points[near] + v * (j - near)
            if np.linalg.norm(points[j] - pred) > 4 + abs(j - near) * 0.5:
                break
        used.append(j)
        dt = np.asarray(used[1:]) - near
        v = dt @ (points[used[1:]] - points[near]) / (dt @ dt)
    if v is not None:
        return v, len(used)


def _turn(r, p, left, right):
    """Find the sub-frame intersection of two pieces of the flight."""
    fps = r["fps"]
    a, b = left[0], right[0]
    before = _ray(p, left, fps)
    after = _ray(p, right, fps)
    if not before or not after:
        return
    v, n = before
    u, m = after
    # A single-frame jump and immediate return cannot establish a tangent.
    for run, count, velocity in ((left, n, v), (right, m, u)):
        if count == 2 and len(run) > 2:
            j, k = run[1:3]
            if (
                abs(k - j) <= 0.1 * fps
                and abs(velocity[1]) * fps > 240
                and (p[k, 1] - p[j, 1]) / (k - j) * velocity[1] < -16
            ):
                return
    if n + m < 5 and (left[1] - left[0] == -1 and right[1] - right[0] == 1):
        return
    # Express impulses at a common 30 Hz, independent of source frame rate.
    (vx, vy), (ux, uy) = v * fps / 30, u * fps / 30
    impulse = vy - uy
    if impulse < 2 or abs(vx - ux) > 0.65 * impulse + 1.5 or vx * ux < -1:
        return
    # A rebound changes height much more than sideways motion. Approach and
    # departure must also agree on where the ball was at the time of impact.
    dt = (p[b, 1] - p[a, 1] - u[1] * (b - a)) / (v[1] - u[1])
    if not -1 <= dt <= b - a + 1:
        return
    dt = min(max(0.0, dt), b - a)
    incoming, outgoing = p[a] + dt * v, p[b] + (dt - (b - a)) * u
    err = float(np.linalg.norm(incoming - outgoing))
    if err > 7 + (b - a) * 0.6:
        return
    point = (incoming + outgoing) / 2
    i = round(a + dt)
    uv = _plane_point(r, i, point)
    if not uv:
        return
    if uv[1] > 0.5:
        # On the near court a rising rebound can still move down the image.
        if vy < 3.0 or uy < -0.35 * vy or uy > 0.6 * vy:
            return
    # A steep far-side descent is ambiguous when interpolating. Accept one
    # only at an observed peak with sustained motion on both sides.
    elif uy > -1.5 or vy < 0.68 * uy or (vy > 2.5 and (a != b or min(n, m) < 3)):
        return
    # Prefer long, consistent runs over turns supported by only two samples.
    score = (min(n, m) + min(impulse, 10) / 5) / (1 + err / 6)
    return score, i, point, uv, a + dt


def _piece(points, a, b, t, xy, positions):
    for j in range(a + 1, b):
        if j <= t:
            q = points[a] + (xy - points[a]) * (j - a) / (t - a)
        else:
            q = points[b] + (xy - points[b]) * (b - j) / (b - t)
        positions[j] = q.round(3).tolist()


def _long_turn(r, raw, found, path, stop):
    """A long gap needs a measured path and a distinct velocity break."""
    _, a, b, tail = path
    hits = {i: found[i] for i in range(a + 1, b + tail + 1) if i in found}
    if len(hits) < 0.55 * (b - a) or not any(b - 1 <= i <= b for i in hits):
        return
    if tail and (b not in hits or dist(hits[b], raw[b][:2]) > 6):
        return
    # Check that highlights really trace the same flight. Suppress stray
    # points from clothing or lines near the edge of the search window.
    left, right = np.array(raw[a][:2]), np.array(raw[b][:2])
    dx = (right[0] - left[0]) / (b - a)
    hits = {i: q for i, q in hits.items() if abs(q[0] - left[0] - dx * (i - a)) < 5}
    if len(hits) < 0.5 * (b - a):
        return
    measured = dict(hits)
    if not tail:
        for i in range(b, min(stop, b + round(0.25 * r["fps"]) + 1)):
            if raw[i]:
                measured[i] = raw[i][:2]
    ids = sorted(measured)
    # A reversal at the far end or a flattening of the descent near the
    # camera. Both sides must be observed, including the landing itself.
    p = np.full((ids[-1] + 1, 2), np.nan)
    for i in ids:
        p[i] = measured[i]
    best = None
    for k, i in enumerate(ids):
        if abs(i - b) > 0.13 * r["fps"] or k < 3 or k + 3 > len(ids):
            continue
        turn = _turn(r, p, ids[max(0, k - 5) : k + 1][::-1], ids[k : k + 6])
        if turn and (not best or turn[0] > best[0]):
            best = turn
    if not best:
        return
    _, i, point, uv, _ = best
    event = {
        "id": f"rebound-{i}",
        "kind": "bounce",
        "frame": i,
        "time_s": round(i / r["fps"], 3),
        "image_xy": point.round(3).tolist(),
        "court_uv": uv,
        "estimated": True,
    }
    return event, hits


def repair(r, raw, video, *, bad=None):
    """Return supported turns, and repair only within single camera shots."""
    fps, pos, cuts = r["fps"], r["positions"], r["_cuts"]
    if len(raw) != len(pos):
        raise ValueError("球路与录像帧数不一致")
    if bad is None:
        bad = ball_pixels.suspect(raw, fps, cuts)
    paths = list(ball_pixels.long_paths(raw, fps, cuts, bad))
    found = ball_pixels.recover(video, raw, fps, cuts, bad=bad, paths=paths) if video is not None else {}
    p = np.array([xy[:2] if xy else [np.nan, np.nan] for xy in raw], dtype=float)
    for j in bad:
        p[j] = np.nan
        pos[j] = None
    bounds = [0, *cuts, len(raw)]
    best = []
    for start, stop in itertools.pairwise(bounds):
        drops = []
        ids = np.flatnonzero(np.isfinite(p[start:stop, 0])) + start
        # Discard interpolation inherited from the other side of an edit.
        if not len(ids):
            pos[start:stop] = [None] * (stop - start)
            continue
        pos[start : ids[0]] = [None] * (ids[0] - start)
        pos[ids[-1] + 1 : stop] = [None] * (stop - ids[-1] - 1)
        gaps = np.flatnonzero(np.diff(ids) > 1)
        for k in gaps:
            a, b = int(ids[k]), int(ids[k + 1])
            # Use two independent extrapolations across a gap. A single line
            # joining its endpoints would erase the very impact being sought.
            spike = any(j in bad for j in range(a + 1, b))
            if spike:
                # The old interpolation can still lead towards a rejected
                # detection. Start again from the two reliable endpoints.
                pos[a : b + 1] = [p[a].tolist()] + [None] * (b - a - 1) + [p[b].tolist()]
                if b - a <= 1 + round(fps * 0.13):
                    pos[a : b + 1] = np.linspace(p[a], p[b], b - a + 1).tolist()
            if b - a > max(3, 0.46 * fps):
                continue
            splits = [(k, k + 1)]
            if spike:
                splits += [(k - 1, k), (k + 1, k + 2)]
                # Edge detections may already be off the incoming tangent.
                # Retry using a longer stable run preceding a false jump.
                splits += [(k - n, k + 1) for n in (1, 2) if k > n and b - ids[k - n] <= 0.46 * fps]
            for split, other in splits:
                if split < 1 or split >= len(ids) - 2:
                    continue
                left = ids[max(0, split - 5) : split + 1][::-1].tolist()
                right = ids[other : other + 6].tolist()
                turn = _turn(r, p, left, right)
                if turn:
                    score, i, point, uv, t = turn
                    if split == k and other == k + 1:
                        _piece(p, a, b, t, point, pos)
                    if all(j in found for j in (i - 1, i, i + 1)) and dist(point, found[i]) < 6:
                        # Prefer a well-supported observation to extrapolation
                        # near a sideline, where one pixel changes the call.
                        measured_uv = _plane_point(r, i, found[i])
                        if measured_uv:
                            point, uv, t = np.asarray(found[i]), measured_uv, i
                    drops.append(
                        (
                            score,
                            {
                                "id": f"rebound-{i}",
                                "kind": "bounce",
                                "frame": i,
                                "time_s": round(float(t) / fps, 3),
                                "image_xy": point.round(3).tolist(),
                                "court_uv": uv,
                                "estimated": True,
                            },
                        )
                    )
        # When a gap ends just before impact the turn itself can still be
        # measured. A sharp reversal well below the player's feet cannot be
        # a racket contact. Require sustained ascent and lateral continuity.
        for k in gaps:
            i = int(ids[k + 1]) + 1
            if i + 2 >= stop or not np.isfinite(p[i - 1 : i + 3]).all():
                continue
            box = r["_tracks"][i].get("near")
            if not box or p[i, 1] < box[1] + 0.65 * box[3]:
                continue
            v, u, tail = np.diff(p[i - 1 : i + 3], axis=0) * fps / 30
            if v[1] < 4 or u[1] > -3 or tail[1] >= 0 or abs(v[0] - u[0]) > 2:
                continue
            uv = _plane_point(r, i, p[i])
            if uv and uv[1] > 0.5:
                drops.append(
                    (
                        10,
                        {
                            "id": f"rebound-{i}",
                            "kind": "bounce",
                            "frame": i,
                            "time_s": round(i / fps, 3),
                            "image_xy": p[i].tolist(),
                            "court_uv": uv,
                        },
                    )
                )
        for path in paths:
            _, a, b, tail = path
            if not start <= a < stop:
                continue
            result = _long_turn(r, raw, found, path, stop)
            for j in range(a + 1, b + tail + 1):
                found.pop(j, None)
            if result:
                event, measured = result
                if tail:
                    end = b + tail + 1
                    while end < stop and (not raw[end] or raw[end][1] < raw[a][1] - 30):
                        found.pop(end, None)
                        end += 1
                    pos[a + 1 : end] = [None] * (end - a - 1)
                    bad.update(range(a + 1, end))
                found.update(measured)
                drops.append((10, event))
        local = []
        for _, e in sorted(drops, key=lambda pair: -pair[0]):
            if not any(abs(e["frame"] - x["frame"]) < 0.2 * fps for x in local):
                local.append(e)
        best.extend(local)
    for i, xy in found.items():
        pos[i] = [round(float(x), 3) for x in xy[:2]]
    r["_reacquired"] = set(found)
    return sorted(best, key=lambda e: e["frame"])


def _near_release(r, events, stop):
    """Resolve a single near-side release mistaken for two separate events."""
    fps, pos = r["fps"], r["positions"]
    for hit in list(events):
        if hit.get("side") != "near" or not hit.get("image_xy"):
            continue
        for bounce in events[:]:
            if bounce["kind"] != "bounce" or bounce["court_uv"][1] <= 0.5:
                continue
            i = bounce["frame"]
            if not 0 < i - hit["frame"] <= 0.2 * fps or not pos[i] or dist(pos[i], hit["image_xy"]) > 22:
                continue
            j = min(stop - 1, i + max(2, round(0.1 * fps)))
            if j <= i or not pos[j] or pos[i][1] - pos[j][1] < 150 * (j - i) / fps:
                continue
            # Same location, then immediate rapid flight away from the near
            # player. The racket was spotted on approach, before release.
            events.remove(bounce)
            hit.update(frame=i, time_s=round(i / fps, 3), image_xy=pos[i], estimated=True)
            break
        else:
            # A face can pass close to an incoming ball before the actual
            # change of direction. Align it to the release where visible.
            h = hit["frame"]
            if not hit["id"].startswith("face-") or not pos[h]:
                continue
            end = min(stop, h + round(0.24 * fps) + 1)
            if not all(pos[h:end]):
                continue
            i = max(range(h, end), key=lambda j: pos[j][1])
            j = i + max(2, round(0.12 * fps))
            if (
                j < stop
                and pos[j]
                and pos[i][1] - pos[h][1] >= 8
                and dist(pos[i], hit["image_xy"]) < 20
                and pos[i][1] - pos[j][1] > 120 * (j - i) / fps
                and not any(h < e["frame"] <= i for e in events)
            ):
                hit.update(frame=i, time_s=round(i / fps, 3), image_xy=pos[i], estimated=True)


def merge(r, events, drops, start, stop):
    fps = r["fps"]
    # A velocity window straddling a camera edit is not a physical bounce.
    events[:] = [
        e
        for e in events
        if e["kind"] != "bounce"
        or not e["id"].startswith("e")
        or not (
            (start and e["frame"] - start < 0.15 * fps)
            or (stop < len(r["positions"]) and stop - e["frame"] <= 0.15 * fps)
        )
    ]
    _near_release(r, events, stop)
    hits = sorted((e for e in events if e["kind"] == "hit"), key=lambda e: e["frame"])
    for drop in drops:
        i = drop["frame"]
        if not start <= i < stop:
            continue
        near = drop["court_uv"][1] > 0.5
        side = "near" if near else "far"
        prev = next((h for h in reversed(hits) if h["frame"] <= i), None)
        nxt = next((h for h in hits if h["frame"] > i), None)
        # Require time to cross the net. Permit an unobserved return if a
        # second flight can have taken place since the preceding contact.
        if prev and (i - prev["frame"] < 0.20 * fps or (prev["side"] == side and i - prev["frame"] < fps)):
            continue
        if nxt and (
            nxt["frame"] - i < 0.06 * fps or (nxt["side"] != side and nxt["frame"] - i < 0.6 * fps)
        ):
            continue
        lo = prev["frame"] if prev else start - 1
        hi = nxt["frame"] if nxt else stop
        # A direct two-tangent intersection has subframe timing. Prefer it
        # to the windowed velocity peak on the same interpolated flight.
        coarse = next(
            (
                e
                for e in events
                if e["id"].startswith("flight-")
                and lo < e["frame"] < hi
                and abs(e["frame"] - i) <= 0.12 * fps
                and (e["court_uv"][1] > 0.5) == near
            ),
            None,
        )
        if coarse:
            # Keep a velocity peak supported by a full run of recovered
            # pixels, instead of moving it to a subframe extrapolation.
            j = coarse["frame"]
            measured = r.get("_reacquired", ())
            if all(x in measured for x in (j - 1, j, j + 1)) and not all(
                x in measured for x in (i - 1, i, i + 1)
            ):
                continue
            events.remove(coarse)
            events.append(drop)
            continue
        if any(
            e["kind"] == "bounce"
            and (e["court_uv"][1] > 0.5) == near
            and (abs(e["time_s"] - drop["time_s"]) < 0.25 or lo < e["frame"] < hi)
            for e in events
        ):
            continue
        events.append(drop)
