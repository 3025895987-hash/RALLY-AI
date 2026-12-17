"""Check unpaired end-of-point returns against short windows of source pixels."""

from math import dist

import cv2
import numpy as np


def _plane(q):
    quad = np.float32(q)
    if quad.shape == (4, 2) and cv2.isContourConvex(quad) and cv2.contourArea(quad, oriented=True) > 500:
        return cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))


def _uv(matrix, point):
    x, y, w = matrix @ [*point, 1]
    return [round(float(x/w), 4), round(float(y/w), 4)] if w > 1e-6 else [99., 99.]


def _spot(a, b, c, prior):
    """Compact bright spot moving relative to *both* adjacent frames."""
    sy, sx = b.shape[0]/360, b.shape[1]/640
    x, y = prior
    x0, y0 = max(0, int((x-8)*sx)), max(0, int((y-10)*sy))
    area = np.s_[y0:int((y+10)*sy)+1, x0:int((x+8)*sx)+1]
    roi = b[area]
    if roi.size < 25:
        return
    motion = cv2.subtract(roi, cv2.max(a[area], c[area]))
    filtered = cv2.GaussianBlur(motion, (3, 3), .8)
    yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
    X, Y = (xx+x0+.5)/sx-.5, (yy+y0+.5)/sy-.5
    score = np.where((roi >= 150) & (filtered >= 8), np.minimum(filtered, 50), 0)
    score = score * np.exp(-((X-x)**2+(Y-y)**2)/45)
    v, u = np.unravel_index(np.argmax(score), score.shape)
    if score[v, u] < 5:
        return
    local = np.where((X-X[0, u])**2+(Y-Y[v, 0])**2 <= 4, score, 0)
    return np.array([(local*X).sum(), (local*Y).sum()])/local.sum()


def _bounce(points, fps):
    """A measured bottom turn with coherent lateral motion, not a fitted landing."""
    ids = list(points)
    n = max(3, round(.16*fps))
    for i in ids:
        left = [j for j in ids if i-n <= j < i]
        right = [j for j in ids if i < j <= i+n]
        if len(left) < n-1 or len(right) < n-1:
            continue
        p = points[i]
        if any(points[j][1] >= p[1] for j in left+right):
            continue
        pre, post = p-points[left[0]], points[right[-1]]-p
        if pre[1] < 5 or post[1] > -4 or pre[0]*post[0] < -1 or abs(post[0]-pre[0]) > abs(pre[0])*.7+2:
            continue
        if all(dist(points[j], p+(points[k]-p)*(j-i)/(k-i)) <= 2.2
               for run, k in ((left, left[0]), (right, right[-1])) for j in run):
            return i


def _follow(cap, start, stop, track, fps):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, start-1):
        return {}
    p = np.array(track[start-1][:2], float)
    velocity = p-track[start-2][:2]
    points, frames = {}, []
    last = start-1
    previous = None
    for frame in range(start-1, stop):
        ok, img = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(grey, (80, 45), interpolation=cv2.INTER_AREA)
        if previous is not None and cv2.absdiff(previous, thumb).mean() > 12:
            break
        previous = thumb
        frames = [*frames[-2:], grey]
        if len(frames) < 3:
            continue
        i = frame-1
        dt = i-last
        prior = p+velocity*dt
        if not (0 <= prior[0] < 640 and 0 <= prior[1] < 360):
            break
        xy = _spot(*frames, prior)
        if xy is None:
            if dt >= 2:
                break
            continue
        if len(points) < 2 and (not track[i] or dist(track[i][:2], xy) > 5):
            break
        velocity, p, last = (xy-p)/dt, xy, i
        points[i] = xy
    return points


def _window(r, hit, previous, stop, matrix):
    """Far-court returns with a reliable outgoing prefix and no measured landing."""
    i, fps, path = hit['frame'], r['fps'], r['positions']
    xy = hit.get('image_xy')
    if not xy or stop-i < .48*fps or not .58 < _uv(matrix, xy)[1] < 1.4:
        return
    # Crossing toward the far court is not enough to overrule a side label.
    if hit.get('side') != 'near':
        if not (previous and previous['kind'] == 'bounce' and previous.get('court_uv', [0, 0])[1] > .55
                and 0 < i-previous['frame'] < .85*fps
                and any(dist(xy, p) < 26 for face in r.get('racket_frames', {}).get(str(i), []) for p in face)):
            return
    for k in range(i+1, min(stop-2, i+round(.65*fps))):
        if not path[k]:
            return
        if k-i >= 4 and xy[1]-path[k][1] > 35 and _uv(matrix, path[k][:2])[1] < .23:
            return k+1


def recover(report, video, *, tracks=None):
    """Return a copy only when pixel evidence supports a new linked first bounce."""
    r = report
    if (r.get('calibration') not in ('manual', 'auto') or r.get('edits')
            or not 12 <= r.get('fps', 0) <= 120 or not r.get('positions')):
        return r
    fps, path = r['fps'], r['positions']
    events = sorted(r['events'], key=lambda e: e['frame'])
    linked = {e.get('shot_id') for e in events}
    cap, attempts = None, 0
    try:
        for j, hit in enumerate(events):
            if hit['kind'] != 'hit' or hit['id'] in linked or hit.get('landing_uv'):
                continue
            i = hit['frame']
            part = next((s for s in r.get('rallies', []) if s['start'] <= hit['time_s'] < s['end']), None)
            if r.get('multi') and not part:
                continue
            end = part['end'] if part else r['duration']
            stop = min(len(path), round(end*fps))
            if j+1 < len(events) and events[j+1]['frame'] < stop:
                stop = events[j+1]['frame']
                if stop-i < 2.2*fps:
                    continue
            q = r.get('court_frames', {}).get(str(i), None if r.get('multi') else r.get('corners'))
            matrix = _plane(q) if q else None
            if matrix is None:
                continue
            previous = events[j-1] if j else None
            if previous and part and previous['time_s'] < part['start']:
                previous = None
            start = _window(r, hit, previous, stop, matrix)
            if not start:
                continue
            if attempts >= 8:
                break
            attempts += 1
            if cap is None:
                cap = cv2.VideoCapture(str(video))
                if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > .5:
                    break
            points = _follow(cap, start, min(stop, start+round(1.3*fps), start+64), path, fps)
            k = _bounce(points, fps)
            if k is None or min(p[1] for m, p in points.items() if m < k) > points[k][1]-6:
                continue
            uv = _uv(matrix, points[k])
            if not (-.65 < uv[0] < 1.65 and -.3 < uv[1] < .34):
                continue
            if any(dist(points[m], p) < 16 for m in points if abs(m-k) <= .12*fps
                   for face in r.get('racket_frames', {}).get(str(m), []) for p in face):
                continue
            if r is report:
                r = dict(report, events=[dict(e) for e in events], positions=list(path))
            updated = r['events'][j]
            if hit.get('side') != 'near':
                updated.update(side='near', estimated=True)
                updated.pop('hit_uv', None)
                updated.pop('stroke', None)
                updated.pop('person_conf', None)
                if tracks is not None and i < len(tracks) and tracks[i].get('near'):
                    updated['hit_uv'] = list(tracks[i]['near'][4:6])
            for m, p in points.items():
                if m <= k+round(.16*fps):
                    r['positions'][m] = p.round(3).tolist()
            r['events'].append(dict(kind='bounce', id=f'terminal-{k}', frame=k, time_s=round(k/fps, 3),
                                    estimated=True, shot_id=hit['id'], court_uv=uv, image_xy=r['positions'][k]))
            if 'court_frames' in r:
                r['court_frames'] = {**r['court_frames'], str(k): q}
    finally:
        if cap is not None:
            cap.release()
    if r is not report:
        r['events'].sort(key=lambda e: e['frame'])
    return r
