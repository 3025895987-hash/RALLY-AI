"""Refine serves, returns and bounce locations independently within each camera shot.

Only detector data enters this module. All windows are bounded by detected cuts.
Positions are in the 640 x 360 tracking image, with time in seconds.
"""
from copy import deepcopy
from math import dist, hypot
from statistics import median

from backend import contact_review as review
from benchmark.racket_merge.continuity import faces


def _fit(points, indices, i):
    """Robust local flight tangent, extrapolated to the possible contact frame."""
    ids = [j for j in indices if points[j] is not None]
    if len(ids) < 3:
        return
    velocity = []
    center = []
    for k in (0, 1):
        v = median(
            (points[b][k] - points[a][k]) / (b - a)
            for a in ids for b in ids if b - a >= 2
        )
        velocity.append(v)
        center.append(median(points[j][k] + v * (i - j) for j in ids))
    return center, velocity


def _hit(i, xy, fps, reason):
    event = dict(id=f"mix-{reason}-{i}", kind="hit", side="far", frame=i,
                 time_s=round(i / fps, 3), estimated=True,
                 image_xy=[round(float(v), 3) for v in xy])
    if reason == "serve":
        event["stroke"] = "serve"
    return event


def _far_launch(points, tracks, start, end, fps):
    """Trace a fast descending flight back to a baseline overhead.

    End is an observation boundary, not necessarily a bounce. Neither the
    lateral target nor the depth of a subsequent landing is a prerequisite.
    """
    fit = _fit(points, range(max(start, end - round(.2 * fps)), end), end)
    if not fit:
        return
    _, velocity = fit
    if velocity[1] * fps < 300:
        return
    candidates = []
    for i in range(max(start, end - round(.7 * fps)), end - max(2, round(.10 * fps)) + 1):
        box = tracks[i].get("far")
        if not box:
            continue
        x, y, _, h, u, v = box
        if abs(v) > .12 or not 0 <= u <= 1 or h <= 0:
            continue
        # Fit only outbound samples. A toss by itself must never count.
        first = max(i, end - round(.2 * fps))
        fitted = _fit(points, range(first, end), i)
        if not fitted:
            continue
        xy, (dx, dy) = fitted
        if not 300 <= dy * fps <= 1400 or abs(dx) > 1.5 * dy:
            continue
        if abs(xy[0] - x) > .65 * h or not .45 * h < y - xy[1] < 1.35 * h:
            continue
        errors = [dist(points[j], [xy[0] + dx * (j-i), xy[1] + dy * (j-i)])
                  for j in range(first, end) if points[j]]
        if median(errors) > max(4., .13 * h):
            continue
        evidence = [points[j] for j in range(max(start, i - round(.12 * fps)), i + 1)
                    if points[j] and abs(points[j][0] - x) < .55 * h
                    and .45 * h < y - points[j][1] < 1.5 * h]
        if evidence:
            cost = dist(xy, (x, y - .85 * h)) + .5 * dist(xy, evidence[-1])
            candidates.append((cost, i, xy))
    return min(candidates) if candidates else None


def _serve(events, points, tracks, start, fps, stop=None):
    """Recover missed far-side serves, including faults and repeated attempts."""
    stop = min(stop if stop is not None else len(points), len(points), len(tracks))
    # Look at the opening and after dead time. Bound every fit by the next
    # recorded contact, including an unlinked own-side bounce at the net.
    windows = []
    since = start
    for index, event in enumerate([*events, {"frame": stop}]):
        end = event["frame"]
        if end - since >= max(3, round(.12 * fps)):
            windows.append((index, since, end))
        since = end + 1
    for index, lo, end in reversed(windows):
        prior = events[index-1] if index else None
        if prior and prior.get("stroke") == "serve" and end - prior["frame"] < 1.2 * fps:
            continue
        # A preceding hit with a rising ball may be a mislabeled toss.
        toss = (prior and prior.get("side") == "far" and not prior.get("stroke")
                and prior["frame"] + 2 < end and points[prior["frame"]]
                and points[prior["frame"] + 2]
                and points[prior["frame"] + 2][1] < points[prior["frame"]][1])
        if prior and not toss:
            lo += round(1.2 * fps)
        if end-lo < 3:
            continue
        # Prefer a longer visible run. Falling into the net can end the run
        # early, and the detector may never emit any landing.
        anchors = [end, *range(lo + max(4, round(.16 * fps)), end)]
        recovered = []
        for anchor in anchors:
            if not points[anchor-1] or anchor-lo<3:
                continue
            launch = _far_launch(points, tracks, lo, anchor, fps)
            if launch is None:
                continue
            _, i, xy = launch
            if toss and i - prior["frame"] < .15 * fps:
                continue
            if index < len(events) and events[index].get("kind") == "hit" and end-i < .18*fps:
                continue
            if any(abs(i-h["frame"]) < 1.2 * fps for h in recovered):
                continue
            recovered.append(_hit(i, xy, fps, "serve"))
            if end-lo < 1.2*fps:
                break
        if recovered:
            recovered.sort(key=lambda event: event["frame"])
            replace = toss and recovered[0]["frame"] - prior["frame"] < .95 * fps
            events[index-1 if replace else index:index] = recovered


def _near_serves(events, points, tracks, pose, start, stop, fps):
    """Find a missed overhead from racket and launch, even without a bounce."""
    # Clip each search to dead time around existing strokes. Classification
    # of already registered contacts also runs on opening a saved report.
    blocked = {i for e in events if e["kind"] == "hit"
               for i in range(e["frame"] - round(.3*fps), e["frame"] + round(1.2*fps))}
    last = start - 2*fps
    for i in range(start, stop - 2):
        if i in blocked or i-last < 1.2*fps or not points[i]:
            continue
        box = tracks[i].get("near")
        if not box or not pose["frames"][i]:
            continue
        x, y, _, h, u, v = box
        px, py = points[i]
        if not (0<=u<=1 and abs(v-1)<.09 and abs(px-x)<.7*h and .55*h<y-py<1.4*h):
            continue
        if not any(dist(face.mean(axis=0), points[i])<.22*h and handle[1]>py+.1*h
                   for _, face, handle, _ in faces(pose, i)):
            continue
        # Require either a descending toss or an upward racket swing.
        prior = range(max(start, i-round(.14*fps)), i)
        toss = any(points[j] and py-points[j][1]>.05*h and abs(px-points[j][0])<.25*h for j in prior)
        rising = any(abs(face[:,0].mean()-px)<.65*h and .15*h<face[:,1].mean()-py<h
                     for j in prior for _,face,_,_ in faces(pose,j))
        if not (toss or rising):
            continue
        departure = _fit(points, range(i, min(stop, i+max(3, round(.14*fps)+1))), i)
        if not departure:
            continue
        origin, (dx,dy) = departure
        if (dist(origin, points[i])>.12*h or dy>0 or not 1.2<hypot(dx,dy)*fps/h<10):
            continue
        events.append(dict(_hit(i, points[i], fps, "serve"), side="near"))
        last = i
    events.sort(key=lambda event: event["frame"])


def _return(a, b, points, tracks, pose, fps):
    """A far-side return must change flight direction within reach of a player.

    When an occlusion spans the turn, use a detected racket and the outgoing
    tangent. Two bounces on opposite halves alone never create a shot.
    """
    candidates = []
    span = round(.32 * fps)
    for i in range(a + round(.12 * fps), b - round(.24 * fps)):
        player = next((tracks[j]["far"] for j in (i, i - 1, i + 1) if "far" in tracks[j]), None)
        if not player:
            continue
        x, y, _, h = player[:4]
        out = _fit(points, range(i + 2, min(b, i + span + 1)), i)
        if not out:
            continue
        q, velocity = out
        if velocity[1] < 0 or hypot(*velocity) * fps < 60:
            continue
        incoming = _fit(points, range(max(a, i - span), i - 1), i)
        centers = [face.mean(axis=0).tolist() for _, face, _, _ in faces(pose, i)]
        # Racket evidence also covers a missing player box at the contact.
        for xy in centers:
            if dist(xy, (x, y)) < h and dist(xy, q) < .5 * h:
                if incoming and dist(xy, incoming[0]) > .7 * h:
                    continue
                candidates.append((dist(q, xy) / h, i, xy, "racket"))
        if not incoming:
            continue
        p, before = incoming
        separation = dist(p, q) / h
        if before[1] > 0 or dist(before, velocity) * fps < 85 or separation > .55:
            continue
        center = [(s + t) / 2 for s, t in zip(p, q)]
        visible = any(pt and dist(center, pt) < .42 * h for pt in points[i-1:i+2])
        # During overlap with a player's head the detector can lock onto a
        # bright cap. Require close tangent agreement and a lateral reversal
        # with short gaps on both sides if the observed contact is unreliable.
        crossing = (
            separation < .2 and before[0] * velocity[0] < 0
            and any(points[max(a, i - round(.12 * fps)):i])
            and any(points[i + 1:min(b, i + round(.20 * fps) + 1)])
        )
        if dist(center, (x, y)) <= h and (visible or crossing):
            candidates.append((separation + .12, i, center, "turn"))
    if candidates:
        _, i, xy, source = min(candidates)
        return _hit(i, xy, fps, source)


def _suppress(events, points, stop, fps):
    for first, second in zip(events[:], events[1:]):
        if first.get("side") != "far" or second.get("side") != "far":
            continue
        i = second["frame"]
        if (i - first["frame"] > max(3, .3 * fps) and points[i - 3] and points[i]
                and points[i][1] > points[i - 3][1] and first["id"].startswith("face-")):
            events.remove(second)
    if not events or not events[-1]["id"].startswith("face-") or events[-1].get("side") != "far":
        return
    # At a cut, the player can gather the dead ball with their racket.
    # Suppress a lingering overlap only if enough following frames exist.
    hit = events[-1]
    i = hit["frame"]
    tail = [p for p in points[i + 1:stop] if p]
    if (len(tail) >= .24 * fps and stop - i <= .65 * fps
            and max(dist(p, hit["image_xy"]) for p in tail) < 22):
        events.pop()


def _align(drop, points, base, start, stop):
    """After a near bounce, perspective can keep image y increasing."""
    if not drop.get("court_uv") or drop["court_uv"][1] <= .5 or drop.get("estimated"):
        return
    i = drop["frame"]
    radius = round(.12 * base["fps"])
    turns = []
    for j in range(max(start + 2, i - radius), min(stop - 2, i + radius + 1)):
        if not all(points[j-2:j+3]):
            continue
        (x0, y0), (x, y), (x1, y1) = points[j-2:j+3:2]
        before, after = y - y0, y1 - y
        if (before > 14 and -.6 * before < after < .45 * before
                and (x - x0) * (x1 - x) >= 0):
            turns.append((before - after, j))
    if not turns:
        return
    _, j = max(turns)
    if i != j and points[j][1] - drop["image_xy"][1] > 8:
        uv = review._ground(base, j, points[j])
        if uv[1] > .5:
            drop.update(frame=j, time_s=round(j / base["fps"], 3),
                        image_xy=points[j], court_uv=uv, estimated=True)


def refine(report, base, pose):
    result = deepcopy(report)
    fps, points, tracks = result["fps"], result["positions"], base["_tracks"]
    bounds = [0, *base["_cuts"], len(points)]
    events = []
    for index, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        local = [e for e in result["events"] if start <= e["frame"] < stop]
        _suppress(local, points, stop, fps)
        _serve(local, points, tracks, start, fps, stop)
        _near_serves(local, points, tracks, pose, start, stop, fps)
        for left, right in zip(local[:], local[1:]):
            if (left.get("court_uv") and right.get("court_uv")
                    and left["court_uv"][1] < .5 < right["court_uv"][1]):
                hit = _return(left["frame"], right["frame"], points, tracks, pose, fps)
                if hit:
                    local.append(hit)
        local.sort(key=lambda e: e["frame"])
        for k, e in enumerate(local):
            if e["kind"] == "bounce":
                lo = local[k - 1]["frame"] + 1 if k else start
                hi = local[k + 1]["frame"] if k + 1 < len(local) else stop
                _align(e, points, base, lo, hi)
            elif e["id"].startswith("mix-"):
                review._classify(base, e)
            key = str(e["frame"])
            if key in base.get("court_frames", {}):
                result.setdefault("court_frames", {})[key] = base["court_frames"][key]
        review.link_landings(local, result)
        hits = [e for e in local if e["kind"] == "hit"]
        if result.get("multi"):
            part = result["rallies"][index]
            part.update(count=len(hits))
            if base.get("_paths"):
                part.update(review._metrics(base["_paths"], hits, fps, start, stop))
        events.extend(local)
    if base.get("_paths"):
        hits = [e for e in events if e["kind"] == "hit"]
        result.update(review._metrics(base["_paths"], hits, fps, 0, len(points)))
    result.update(events=events, vision="contact-review-mix")
    return result
