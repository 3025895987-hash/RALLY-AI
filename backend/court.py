"""Fit the painted lines of a singles court in the 640 x 360 analysis frames.

The court plane uses singles width and baseline-to-baseline length as units.
Do not fit the top of the net: unlike paint it is above the plane.
"""
import cv2
import numpy as np


_UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
_SERVICE = 18 / 78
_ALLEY = 4.5 / 27
_LINES = np.float32([
    [[0, 0], [1, 0]], [[0, 1], [1, 1]],
    [[0, _SERVICE], [1, _SERVICE]], [[0, 1-_SERVICE], [1, 1-_SERVICE]],
    [[0, 0], [0, 1]], [[1, 0], [1, 1]],
    [[-_ALLEY, 0], [-_ALLEY, 1]], [[1+_ALLEY, 0], [1+_ALLEY, 1]],
    [[.5, _SERVICE], [.5, 1-_SERVICE]],
])


def _paint(frame):
    # A thin bright stripe is brighter than BOTH sides. This rejects wide
    # bright regions and most edges where the colour of the surface changes.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h = np.zeros_like(gray)
    v = np.zeros_like(gray)
    h[4:-4] = cv2.subtract(gray[4:-4], cv2.max(gray[:-8], gray[8:]))
    v[:, 4:-4] = cv2.subtract(gray[:, 4:-4], cv2.max(gray[:, :-8], gray[:, 8:]))
    return h, v


def _segments(ridge, horizontal):
    """Return lines (slope, intercept), using x as a function of y for sidelines."""
    lines = cv2.HoughLinesP((ridge > 18).astype('uint8'), 1, np.pi / 360, 26,
                            minLineLength=42, maxLineGap=13)
    if lines is None:
        return []
    x, y, X, Y = lines.reshape(-1, 4).astype(float).T
    if not horizontal:
        x, y, X, Y = y, x, Y, X
    length = np.abs(X - x)
    valid = (length >= 38) & (np.abs(Y - y) < length * (.16 if horizontal else 1.45))
    selected = []
    mid = 320 if horizontal else 180
    for i in np.argsort(-length * valid):
        if not valid[i]:
            break
        m = (Y[i] - y[i]) / (X[i] - x[i])
        b = y[i] - m*x[i]
        pos = b + mid*m
        if not (24 < pos < (348 if horizontal else 616)):
            continue
        if any(abs(pos - (d + mid*k)) < 5 and abs(m-k) < .055 for k,d in selected):
            continue
        selected.append((m, b))
        if len(selected) == 18:
            break
    return selected


def _project(quads, points):
    """Batch unit-square to quadrilateral homographies, without repeated solves."""
    a, b, c, d = np.moveaxis(quads, 1, 0)
    s, t, r = b-c, d-c, a-b+c-d
    def det(x, y):
        return x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0]
    denom = det(s, t)
    g = (det(r, t) / denom)[:, None, None]
    h = (det(s, r) / denom)[:, None, None]
    u, v = points.reshape(-1, 2).T[:, None, :, None]
    numer = a[:, None]*(1-u-v) + b[:, None]*((1+g)*u) + d[:, None]*((1+h)*v)
    return numer / (1 + g*u + h*v)


def _hypotheses(h, v):
    horiz = _segments(h, True)
    sides = _segments(v, False)
    # A worn far baseline can be faint but still have a very distinct row peak.
    strength = np.minimum(h[:, 205:435], 65).mean(axis=1)
    peaks = []
    for row in np.argsort(-strength[44:162]) + 44:
        if strength[row] < 5 or len(peaks) == 8:
            break
        if any(abs(row-other) < 5 for other in peaks):
            continue
        peaks.append(row)
        if not any(abs(row-m*320-b) < 1.5 and abs(m) < .025 for m,b in horiz):
            horiz.append((0, row))
    top = [(m,b) for m,b in horiz if 28 < m*320+b < 181]
    bottom = [(m,b) for m,b in horiz if m*320+b > 174]
    left = [(m,b) for m,b in sides if m < .12 and m*180+b < 342][:5]
    right = [(m,b) for m,b in sides if m > -.12 and m*180+b > 298][:5]
    if not (top and bottom and left and right):
        return None
    def crossing(side, base):
        k, d = np.array(side).T[:, :, None]
        m, b = np.array(base).T
        x = (k*b+d) / (1-k*m)
        return np.stack((x, x*m+b), axis=-1)
    a, b = crossing(left, top), crossing(right, top)
    c, d = crossing(right, bottom), crossing(left, bottom)
    far = b[None, :, :, 0] - a[:, None, :, 0]
    near = c[None, :, :, 0] - d[:, None, :, 0]
    height = d[:, :, None, 1] - a[:, None, :, 1]
    ok = ((far[:, :, None, :] > 65) & (near[:, :, :, None] > 155)
          & (near[:, :, :, None] > far[:, :, None, :]*.98)
          & (near[:, :, :, None] < far[:, :, None, :]*5.5)
          & (height[:, None] > 87) & (np.abs(c[None,:,:,1]-d[:,None,:,1])[:,:,:,None]<62))
    l, r, j, i = np.where(ok)
    if not len(l):
        return None
    q = np.stack((a[l,i], b[r,i], c[r,j], d[l,j]), axis=1)
    # Try the observed upper stripe as a service line too. Its position on
    # the ground is known, so the missing far baseline can be recovered.
    ext = _UNIT.copy()
    ext[:2, 1] = -_SERVICE/(1-_SERVICE)
    candidates = np.vstack((q, _project(q, ext)))
    return candidates[_valid(candidates)].astype(np.float32)


def _valid(q):
    a, b, c, d = np.moveaxis(q, 1, 0)
    near, far = c[:, 0]-d[:, 0], b[:, 0]-a[:, 0]
    return ((q.min(axis=(1,2)) >= 0) & (q[:,:,0].max(axis=1) <= 639)
            & (q[:,:,1].max(axis=1) <= 359) & (far > 57) & (near > 152)
            & (near < 6*far) & (near > .98*far)
            & (d[:,1]-a[:,1] > 90) & (c[:,1]-b[:,1] > 90)
            & (np.abs(a[:,0]+b[:,0]-c[:,0]-d[:,0]) < 195))


def _support(q, paint, radius=2):
    """Measure independent support for each predicted stripe along its length."""
    ends = _project(q, _LINES).reshape(len(q), len(_LINES), 2, 2)
    t = np.linspace(.035, .965, 24, dtype=np.float32)[None,None,:,None]
    xy = ends[:,:,0:1]*(1-t) + ends[:,:,1:2]*t
    x, y = np.moveaxis(np.rint(xy).astype(np.int32), -1, 0)
    inside = (x >= 0) & (x < 640) & (y >= 0) & (y < 360)
    x, y = x.clip(0, 639), y.clip(0, 359)
    strength = []
    for plane, s in zip(paint, (slice(4), slice(4, None))):
        size = 2*radius+1
        wide = cv2.dilate(plane, np.ones((size,size), np.uint8))
        # Crowds and noise contain many short bright features. A genuine
        # stripe should have substantially less support on either side.
        hit = np.clip((wide.astype('f')-8)/38, 0, 1)
        xx, yy = x[:,s], y[:,s]
        if s.start is None:
            clutter = hit[(yy-7).clip(0,359),xx] + hit[(yy+7).clip(0,359),xx]
        else:
            clutter = hit[yy,(xx-8).clip(0,639)] + hit[yy,(xx+8).clip(0,639)]
        strength.append(((hit[yy,xx] - .38*clutter)*inside[:,s]).mean(axis=2))
    return np.hstack(strength)


def _scores(s):
    # The singles sidelines, baselines and at least two interior markings
    # must agree. Doubles alleys add evidence, but can be absent.
    inside = s[:, [2,3,8]]
    score = s[:,:6].sum(axis=1) + s[:,8] + .46*s[:,6:8].sum(axis=1)
    valid = ((s[:,4:6].min(axis=1) > .34) & (s[:,0:2].sum(axis=1) > .6)
             & ((inside > .28).sum(axis=1) >= 2) & (score > 4.0))
    return score*valid


def _locate(paint):
    candidates = _hypotheses(*paint)
    if candidates is None or not len(candidates):
        return None
    scores = _scores(_support(candidates, paint))
    if not scores.max():
        return None
    q = candidates[scores.argmax()]
    return _refine(q, paint)


def _fit_line(plane, start, end):
    """Robustly fit a narrow paint stripe near a candidate line, y = m*x+b."""
    x0, y0 = start
    x1, y1 = end
    m = (y1-y0)/(x1-x0)
    b = y0 - m*x0
    x = np.linspace(x0, x1, 96).round().astype(int)
    # At each station estimate the stripe centre from the local contrast.
    # Ignore a station altogether when the paint is obscured.
    y = np.rint(m*x+b).astype(int)[:,None] + np.arange(-4, 5)
    weights = np.clip(plane[y.clip(0, len(plane)-1), x[:,None]].astype(float)-7, 0, 80)
    total = weights.sum(axis=1)
    centres = (weights*y).sum(axis=1)/np.maximum(total, 1)
    base = np.minimum(total, 34)
    for radius in (4.5, 2.5):
        residual = (centres - (m*x+b))/radius
        w = base*np.maximum(0, 1-residual**2)**2
        if np.count_nonzero(w > 2) < 25:
            break
        mean = np.dot(w, x)/w.sum()
        dx = x-mean
        variance = np.dot(w, dx**2)
        if variance < w.sum()*(x1-x0)**2*.016:
            break
        m = np.dot(w*dx, centres)/variance
        b = np.dot(w, centres)/w.sum() - m*mean
    return m, b


def _refine(q, paint):
    h, v = paint
    a, b, c, d = q
    top, bottom = _fit_line(h, a, b), _fit_line(h, d, c)
    left = _fit_line(v.T, a[::-1], d[::-1])
    right = _fit_line(v.T, b[::-1], c[::-1])

    def meet(base, side):
        m, b = base
        k, d = side
        x = (k*b+d)/(1-k*m)
        return x, m*x+b

    fitted = np.array([meet(top,left), meet(top,right), meet(bottom,right), meet(bottom,left)])
    return fitted if _valid(fitted[None])[0] and np.max(abs(fitted-q)) < 7 else q


def estimate(frames, fps):
    """Return a static court or indexed courts. None requests manual verification."""
    if not len(frames):
        return None
    last = len(frames)-1
    step = max(1, round(.4*fps))
    indices = sorted({0, last//2, last, *range(0, last, step)})
    fits = {}

    def sample(i):
        q = _locate(_paint(frames[i]))
        if q is not None:
            fits[i] = q

    for i in indices:
        sample(i)
    if len(fits) < .65*len(indices):
        return None
    # A pan can start and stop between two observations. Where the painted
    # corners actually move, shorten the spacing to about 80 ms.
    times = sorted(fits)
    if (times[0] > step or last-times[-1] > step
            or any(b-a > 3*step for a,b in zip(times,times[1:]))):
        return None
    moving = []
    for a, b in zip(times, times[1:]):
        if np.max(abs(fits[a]-fits[b])) > 2:
            moving.extend(range(a+1, b, max(1, round(fps*.08))))
    for i in moving:
        sample(i)
    times = sorted(fits)
    q = np.stack([fits[t] for t in times])
    centre = np.median(q, axis=0)
    if np.max(np.abs(q-centre)) < 2:
        return {"corners": centre.round(4).tolist()}
    # Remove isolated jumps even during a smooth pan. Use actual frame
    # intervals because the anchors are not evenly spaced.
    if len(times) > 2:
        delta = np.diff(times)
        part = (delta[:-1]/(delta[:-1]+delta[1:]))[:,None,None]
        expected = q[:-2] + part*(q[2:]-q[:-2])
        excursion = np.max(abs(q[1:-1]-expected), axis=(1,2))
        travel = np.max(abs(q[2:]-q[:-2]), axis=(1,2))
        bad = np.flatnonzero(excursion > np.maximum(5, travel*.8))
        q[bad+1] = expected[bad]
    # At a camera cut do not interpolate a fictional court between shots.
    for j in np.flatnonzero(np.max(abs(np.diff(q, axis=0)), axis=(1,2)) > 13):
        a, b = times[j], times[j+1]
        for i in range(a+1, b):
            sample(i)
            if i not in fits:
                return None
    fits.update(zip(times, q))
    times = sorted(fits)
    q = np.stack([fits[t] for t in times])
    grid = np.arange(last+1)
    xy = np.stack([np.interp(grid, times, series)
                   for series in q.reshape(len(q),8).T], axis=1).reshape(-1,4,2)
    out = {str(i): points for i,points in enumerate(xy.round(4).tolist())}
    return {"corners": out["0"], "frames": out}
