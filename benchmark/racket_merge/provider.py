"""Rally analyzer with the standard two-stage racket model and cross-source fusion."""
from bisect import bisect_left

FUSION_SECONDS = .15


def merge(events):
    """Keep original times and IDs. Coalesce only across sources on the same side."""
    by_side = {'near': [], 'far': []}
    for e in events:
        if e['kind']=='hit' and not e['id'].startswith('face-'):
            by_side[e['side']].append((e['time_s'], e['id']))
    for times in by_side.values():
        times.sort()
    kept, pairs = [], []
    for e in events:
        if e['kind']=='hit' and e['id'].startswith('face-'):
            times = by_side[e['side']]
            t = e['time_s']
            idx = bisect_left(times, (t,))
            closest = min(times[max(0,idx-1):idx+1], key=lambda p:abs(t-p[0]), default=None)
            if closest and abs(t-closest[0]) <= FUSION_SECONDS+1e-9:
                pairs.append(dict(original=closest[1], racket=e['id'], side=e['side'],
                                  original_s=closest[0], racket_s=t, delta_ms=round(abs(t-closest[0])*1000)))
                continue
        kept.append(e)
    return kept, pairs
