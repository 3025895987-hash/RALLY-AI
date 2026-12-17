"""Refine singles contacts with measured player boxes and short track gaps."""
from math import dist
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from benchmark.racket_open.provider import _infer, NO_HIT
from benchmark.racket_merge.continuity import faces
from . import adapter, ball_pixels, movement, rebounds, shot_segments


def _ground(r, i, xy):
    points = r.get('court_frames', {}).get(str(i), r['corners'])
    plane = cv2.getPerspectiveTransform(np.float32(points), np.float32([[0,0],[1,0],[1,1],[0,1]]))
    u, v, z = plane @ [*xy, 1]
    return [round(float(u / z), 4), round(float(v / z), 4)]


def _by_racket(pose, a, b, point, limit):
    return any(dist(face.mean(axis=0), point) <= limit
               for i in range(a, b) for _, face, _, _ in faces(pose, i))


def _gap_events(r, pose, events, start, stop):
    # Intersect two independently observed velocities. No straight-line
    # interpolation through a hidden contact and no extrapolation across edits.
    fps, points = r['fps'], r['positions']
    span = max(2, round(.1 * fps))
    observed = [i for i in range(start, stop) if points[i] is not None]
    for a, b in zip(observed, observed[1:]):
        if (not 1 < b-a <= .45 * fps or a-span < start or b+span >= stop
                or any(x is None for x in points[a-span:a]+points[b+1:b+span+1])):
            continue
        incoming = (np.array(points[a])-points[a-span])/span
        outgoing = (np.array(points[b+span])-points[b])/span
        # The measured runs must change vertical direction, or flatten sharply
        # into a bounce below the net after a steep descent.
        if abs(incoming[1])*fps < 90 or incoming[1]*outgoing[1] >= 0:
            continue
        def lines(k):
            return points[a]+incoming*(k-a), points[b]+outgoing*(k-b)
        i = min(range(a+1, b), key=lambda k: dist(*lines(k)))
        left, right = lines(i)
        if dist(left, right) > 12 or any(abs(e['frame']-i) < .2*fps for e in events):
            continue
        point = (left+right)/2
        if not (0 <= point[0] < 640 and 0 <= point[1] < 360):
            continue
        side = 'near' if incoming[1] > 0 else 'far'
        box = r['_tracks'][i].get(side)
        if not box:
            continue
        x, y, _, h, _, _ = box
        contact = dict(frame=i, estimated=True, time_s=round(i/fps, 3),
                       image_xy=point.round(2).tolist(), id=f'turn-{i}')
        if (abs(outgoing[1])*fps > 80 and incoming @ outgoing < 0
                and abs(point[1]-y) <= .72*h and abs(point[0]-x) <= .9*h
                and _by_racket(pose, a, b+1, point, .55*h)
                and not any(e.get('side') == side and abs(e['frame']-i) < .55*fps for e in events)):
            events.append(dict(contact, kind='hit', side=side))
        elif (side == 'near' and b-a <= .24*fps and abs(outgoing[1]) < .18*incoming[1]
              and incoming[0]*outgoing[0] > 0 and point[1] > y-.4*h
              and r['calibration'] != 'estimated'):
            uv = _ground(r, i, point)
            if (-.2 < uv[0] < 1.2 and .5 < uv[1] < 1.2
                    and any(e.get('side')=='near' and 0 < e['frame']-i < .65*fps for e in events)):
                events.append(dict(contact, kind='bounce', court_uv=uv))


def _lob(r, pose, events, start, stop):
    # The outgoing lob still travels up-screen. Require acceleration after
    # a deep bounce, a racket at the turn, then a sustained climb to the top.
    fps, p = r['fps'], r['positions']
    span = max(2, round(.14 * fps))
    for drop in list(events):
        if drop['kind'] != 'bounce' or drop['court_uv'][1] > .25:
            continue
        first = drop['frame']
        end = min(stop, first+round(1.25*fps))
        if any(e['kind']=='hit' and first < e['frame'] < end for e in events):
            continue
        for i in range(first+span, end-span):
            box = r['_tracks'][i].get('far')
            if not box or any(v is None for v in p[i-span:i+span+1]):
                continue
            x, y, _, h, _, v = box
            if v > .09 or abs(p[i][0]-x) > .9*h or abs(p[i][1]-y) > .4*h:
                continue
            before = (np.array(p[i])-p[i-span])*fps/span
            after = (np.array(p[i+span])-p[i])*fps/span
            if not (after[1] < -100 and before[1]-after[1] > 45
                    and abs(before[0]-after[0]) > 20
                    and any(q and q[1] < 10 for q in p[i+span:end])
                    and _by_racket(pose, i, i+span+1, p[i], .44*h)):
                continue
            events.append(dict(id=f'lob-{i}', kind='hit', frame=i, time_s=round(i/fps, 3),
                               side='far', estimated=True, image_xy=p[i]))
            break


def _classify(r, event):
    i, side = event['frame'], event['side']
    box = r['_tracks'][i].get(side)
    if not box:
        return
    x, y, w, h, u, v = box
    if r['calibration'] != 'estimated':
        event['hit_uv'] = [u, v]
    contact = event.get('image_xy')
    if event.get('stroke') or not contact:
        return
    # A rear view reverses the sign on the far court. Assume right-handed
    # strokes; leave overheads and close-to-body contacts unclassified.
    offset = (contact[0]-x) * (1 if side == 'near' else -1)
    low = -.68 if abs(offset) > .45*h else -.59
    if .15*h <= abs(offset) <= max(w, h)*1.15 and low*h < contact[1]-y < .62*h:
        event['stroke'] = 'forehand' if offset > 0 else 'backhand'


def _snap_bounce(r, event, start, stop):
    # A predicted bounce can lag a very steep descent. Move the marker to
    # the measured vertical extremum only when both sides are visible.
    if event['kind'] != 'bounce' or r['calibration']=='estimated':
        return
    p, i, fps = r['positions'], event['frame'], r['fps']
    radius = max(1, round(.1*fps))
    a, b = max(start, i-radius), min(stop, i+radius+1)
    if not p[i] or not all(p[a:b]):
        return
    j = max(range(a,b), key=lambda k:p[k][1])
    if (start < j < stop-1 and p[j-1] and p[j+1] and p[j][1] > max(p[j-1][1],p[j+1][1])
            and p[j][1]-p[i][1] > 6):
        event.update(frame=j, time_s=round(j/fps,3), image_xy=p[j], court_uv=_ground(r,j,p[j]))


def _metrics(paths, hits, fps, start, stop):
    stats = {'distance':{}, 'tracked_seconds':{}, 'active_seconds':{}}
    for side, segments in paths.items():
        subset = [seg for seg in segments if start <= seg[0][0] < stop]
        summary = movement._summary(subset, fps, stop-start, [h['frame'] for h in hits if h['side']==side])
        if summary:
            for k, value in zip(stats, summary):
                stats[k][side] = value
    return stats


def link_landings(events, r):
    """Pair at most one first bounce with a hit, in the same camera shot."""
    shot = None
    for e in events:
        if e['kind']=='hit':
            shot = e
            continue
        e.pop('shot_id',None)
        if not shot or not e.get('court_uv') or e['time_s']<=shot['time_s']:
            continue
        # A detection on the striker's own half cannot be the destination
        # of their return. Keep it available in the raw replay.
        v = e['court_uv'][1]
        if (shot['side']=='near' and v>.5) or (shot['side']=='far' and v<.5):
            continue
        missing = 0
        for xy in r['positions'][shot['frame']+1:e['frame']]:
            missing = 0 if xy else missing+1
            if missing >= r['fps']:
                break
        else:
            e['shot_id'] = shot['id']
        shot = None


def finalize(r, pose, *, raw=None, video=None, allow_empty=False):
    # A recovered ball near a racket is not, on its own, a second stroke.
    # Keep enhanced replay positions out of contact proposal generation.
    replay = dict(r, positions=r['positions'].copy())
    drops = []
    if raw is not None:
        bad = ball_pixels.suspect(raw, r['fps'], r['_cuts'])
        drops = rebounds.repair(replay, raw, video, bad=bad)
        for i in bad:
            # The pre-filter may have interpolated *towards* the bad point,
            # leaving a turn even after it is removed. Replace those links too.
            a = b = i
            while a and a not in r['_cuts'] and raw[a-1] is None:
                a -= 1
            while b+1 < len(raw) and b+1 not in r['_cuts'] and raw[b+1] is None:
                b += 1
            r['positions'][a:b+1] = replay['positions'][a:b+1]
        def valid(e):
            i = e['frame']
            if i in bad:
                return False
            if e['kind'] == 'bounce':
                # A false excursion followed by reacquisition can create
                # an apparent turn even when the actual flight is straight.
                for j in range(i-1, max(-1, i-1-round(.15*r['fps'])), -1):
                    if j+1 in r['_cuts']:
                        break
                    if raw[j]:
                        return j not in bad
            return True
        r['events'] = [e for e in r['events'] if valid(e)]
    cuts = r.pop('_cuts')
    paths = r.pop('_paths', {})
    fps = r['fps']
    events = shot_segments.refine(r, pose, cuts)
    bounds = [0, *cuts, len(r['positions'])]
    parts, reviewed = [], []
    for start, stop in zip(bounds, bounds[1:]):
        local = [e for e in events if start <= e['frame'] < stop]
        _gap_events(r, pose, local, start, stop)
        _lob(r, pose, local, start, stop)
        for event in local:
            _snap_bounce(r, event, start, stop)
        if raw is not None:
            rebounds.merge(replay, local, drops, start, stop)
        local.sort(key=lambda e: e['time_s'])
        link_landings(local, replay)
        hits = [e for e in local if e['kind']=='hit']
        for e in hits:
            _classify(r, e)
        part = dict(start=start/fps, end=stop/fps, complete=False, count=len(hits))
        if paths and cuts:
            part.update(_metrics(paths, hits, fps, start, stop))
        parts.append(part)
        reviewed.extend(local)
    hits = [e for e in reviewed if e['kind']=='hit']
    if not hits and not allow_empty:
        raise ValueError(NO_HIT)
    if paths:
        r.update(_metrics(paths, hits, fps, 0, bounds[-1]))
    if cuts:
        r.update(rallies=parts, multi=True)
    r.pop('_tracks')
    if 'court_frames' in r:
        keep = {0, r['cover_frame'], bounds[-1]-1, *cuts, *(e['frame'] for e in reviewed)}
        r['court_frames'] = {k:v for k,v in r['court_frames'].items() if int(k) in keep}
    return dict(r, events=reviewed, positions=replay['positions'], landing_links=True)


def ordered(folder, progress, corners=None, *, postprocess=None):
    folder = Path(folder).resolve()
    def relay(value, label):
        if value < 98:
            progress(min(value, 92), label)
    relay.stopping = getattr(progress, 'stopping', None)
    result = adapter.analyze(folder, relay, corners, enriched=True)
    progress(93, '识别球拍与击球动作')
    with adapter._slot(progress), tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        pose = _infer(folder/'video.mp4', work, progress, result, 'v1')
        progress(96, '核对击球与落点')
        raw = json.loads((folder/'.ball-cache.json').read_bytes())['positions']
        # finalize removes the tracks, paths and cut list from the public
        # report. Keep those detector inputs available for serve and return detection.
        base = result.copy() if postprocess is not None else None
        final = finalize(result, pose, raw=raw, video=folder/'video.mp4',
                         allow_empty=postprocess is not None)
        if postprocess is not None:
            final = postprocess(final, base, pose)
            if not any(e["kind"] == "hit" for e in final["events"]):
                raise ValueError(NO_HIT)
        adapter._check_stop(progress)
        (work/'rackets.json').replace(folder/'rackets.json')
    progress(98, '生成个人报告')
    return final
