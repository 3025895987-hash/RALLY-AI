"""Refine singles rallies using the cleaned 640 × 360 track."""
import cv2
import numpy as np

from ..racket_open.contact import contacts


def _plane_point(geometry, i, point):
    # Moving-camera archives can have sparse keyframes. Interpolate the
    # corners first, never the coefficients of the homography.
    moving = geometry.get('court_frames')
    corners = geometry.get('corners')
    if moving:
        keys = sorted(map(int, moving))
        lo = max((k for k in keys if k <= i), default=keys[0])
        hi = min((k for k in keys if k >= i), default=keys[-1])
        a = (i-lo) / max(1, hi-lo)
        corners = (1-a)*np.float32(moving[str(lo)]) + a*np.float32(moving[str(hi)])
    if corners is None:
        return None
    hom = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0,0],[1,0],[1,1],[0,1]]))
    x, y, z = hom @ [*point, 1.]
    if abs(z) > 1e-8 and -.1 < x/z < 1.1 and -.1 < y/z < 1.1:
        return [round(float(x/z),4), round(float(y/z),4)]


def _bounces(p, fps, geometry):
    # A rebound changes mostly vertical velocity. Near the camera, continued
    # approach offsets part of the ball's upward jump in image coordinates.
    w = max(1, round(.15*fps))
    if len(p) < 2*w+1:
        return
    speed = (p[w:]-p[:-w]) * (fps/(30*w))
    jumps = speed[:-w,1]-speed[w:,1]
    for j in np.flatnonzero(jumps>3.):
        i = int(j)+w
        if not np.isfinite(p[i-w:i+w+1]).all():
            continue
        if np.nanmax(jumps[max(0,j-w):j+w+1]) > jumps[j]:
            continue
        if abs(speed[i,0]-speed[j,0]) > .5*jumps[j]:
            continue
        uv = _plane_point(geometry, i, p[i])
        if uv is None or (uv[1]>.5 and (speed[i,1]<-3 or speed[j,1]<3)):
            continue
        yield dict(id=f'flight-{i}', kind='bounce', frame=i, time_s=round(i/fps,3),
                   image_xy=p[i].tolist(), court_uv=uv)


def refine(events, positions, fps, pose, geometry, *, same_side=True, contact_evidence=None):
    """Resolve short, conflicting hit sequences, then backfill plausible rebounds."""
    p = np.asarray([pt[:2] if pt is not None else [np.nan,np.nan] for pt in positions])
    racket = contacts(positions, fps, pose) if contact_evidence is None else contact_evidence
    audit = []
    kept = [e for e in events if e['kind']=='bounce']
    hits = [e for e in events if e['kind']=='hit']
    w = max(1, round(.15*fps))

    def support(e):
        return any(h['side']==e['side'] and abs(h['frame']-e['frame'])<=.05*fps for h in racket)

    def rank(e):
        # A near-side return sends the ball sharply up the picture. Far-side
        # returns can initially climb OR fall, so prefer a direct face contact.
        i = e['frame']
        j = min(len(p)-1, i+w)
        up = j>i and p[i,1]-p[j,1] > 3*(j-i)*30/fps
        return (e['side']=='near' and bool(up), support(e), not e['id'].startswith('face-'))

    # A near-side rebound should continue towards the camera. If horizontal
    # travel reverses AND the outgoing climb exceeds the incoming descent,
    # the impulse is more consistent with a near-side return.
    for b in kept[:]:
        i = b['frame']
        uv = b.get('court_uv')
        if not uv or uv[1] < .5 or i < w or i+w >= len(p):
            continue
        if not np.isfinite(p[i-w:i+w+1]).all():
            continue
        vx, vy = (p[i]-p[i-w]) * (fps/(30*w))
        ux, uy = (p[i+w]-p[i]) * (fps/(30*w))
        if vx*ux < 0 and vy>0 and -uy > max(3.,vy):
            kept.remove(b)
            hits.append({k:v for k,v in dict(b, kind='hit', side='near').items() if k!='court_uv'})
            audit.append(dict(action='near_return', id=b['id']))
    hits.sort(key=lambda e:e['frame'])
    groups = []
    for e in hits:
        prev = groups[-1][0] if groups else None
        if same_side and prev and prev['side']==e['side'] and e['frame']-prev['frame'] <= .7*fps:
            groups[-1].append(e)
        else:
            groups.append([e])
    hits = []
    for g in groups:
        winner = max(g, key=rank)
        hits.append(winner)
        for h in g:
            if h is not winner:
                audit.append(dict(action='duplicate', removed=h['id'], kept=winner['id']))

    # Opposite-side calls on the same swing often come from a high racket.
    # In such conflicts keep the original player's side assignment.
    unique = []
    for h in hits:
        if unique and h['side'] != unique[-1]['side'] and h['frame']-unique[-1]['frame'] <= .15*fps:
            a = unique.pop()
            if a['id'].startswith('face-'):
                a, h = h, a
            audit.append(dict(action='duplicate', removed=h['id'], kept=a['id']))
            h = a
        unique.append(h)
    hits = unique
    for b in _bounces(p, fps, geometry):
        if any(abs(e['frame']-b['frame'])<=.25*fps for e in kept):
            continue
        overlap = [e for e in hits if abs(e['frame']-b['frame'])<=.15*fps]
        if any(support(e) for e in overlap):
            continue
        for h in overlap:
            hits.remove(h)
        audit.append(dict(action='bounce', added=b['id'], removed=[h['id'] for h in overlap]))
        kept.append(b)
    return sorted(kept+hits, key=lambda e:e['frame']),audit
