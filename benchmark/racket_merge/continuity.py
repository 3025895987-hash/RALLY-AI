"""Additional singles experiment. Look for near returns through brief TrackNet dropouts."""
import cv2
import numpy as np

from . import flight

# Movement per 1/30 second in the 640x360 tracking coordinates. Limits apply to
# track reliability and additional inferred shots only; the base track is read-only.
MAX_STEP = 48.
FIT_SECONDS = .10
LOOKAHEAD_SECONDS = .20


def segments(p, fps):
    span = max(2, round(FIT_SECONDS*fps))
    steps = np.linalg.norm(np.diff(p,axis=0),axis=1)*fps/30
    edges = np.diff(np.r_[0,steps<MAX_STEP,0])
    return [(int(a),int(b)) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
            if b-a>=span]


def faces(pose, i):
    scale = np.array([640/pose['width'],360/pose['height']])
    for n,box in enumerate(pose['frames'][i]):
        xy = np.asarray(box['points'])[:,:2]*scale
        size = max(np.linalg.norm(xy[0]-xy[1]),np.linalg.norm(xy[3]-xy[4]))
        yield n,xy[[0,1,3,4]],xy[2],size


def outgoing(p, j, point, incoming, horizon, fps):
    """Require a measured outgoing segment on the other side of the gap."""
    for k in range(j,min(len(p)-1,j+horizon+1)):
        to_next = (p[k]-point)/(k-j+.5)
        velocity = p[k+1]-p[k]
        if (velocity[1]<0 and to_next[1]<0 and incoming@velocity<0 and velocity@to_next>0
                and max(np.linalg.norm(to_next),np.linalg.norm(velocity))*fps/30<=MAX_STEP):
            return k


def crossing(p, fps, pose, end):
    span = max(2,round(FIT_SECONDS*fps))
    horizon = round(LOOKAHEAD_SECONDS*fps)
    # Extrapolate an incoming down-screen segment. Never replace the measured track.
    velocity = (p[end]-p[end-span])/span
    if velocity[1]<=0:
        return
    for j in range(end+1,min(len(p),end+horizon+1)):
        mid = j-.5
        point = p[end]+velocity*(mid-end)
        if not (0<=point[0]<640 and 0<=point[1]<360):
            continue
        for left,a,u,d in faces(pose,j-1):
            for right,b,v,m in faces(pose,j):
                # Pair nearby handles. A high swing may straddle the side boundary.
                if (u[1]+v[1])/2<160 or np.linalg.norm(u-v)>2*max(d,m):
                    continue
                swept = cv2.convexHull(np.float32(np.vstack([a,b])))
                gap = max(0.,-cv2.pointPolygonTest(swept,tuple(map(float,point)),True))
                if gap>3+.25*max(d,m):
                    continue
                k = outgoing(p,j,point,velocity,horizon,fps)
                if k is not None:
                    return dict(action='gap_return',end_frame=end,frame=j,time_s=round(mid/fps,3),
                                estimate_xy=point.round(3).tolist(),outgoing=k,
                                gap_px=round(gap,3),proposals=[left,right])


def _remove_isolated(events,valid,audit):
    kept = []
    for e in events:
        if e['kind']=='hit' and not valid[e['frame']]:
            audit.append(dict(action='isolated',id=e['id'],frame=e['frame'],time_s=e['time_s']))
        else:
            kept.append(e)
    return kept


def refine(events,positions,fps,pose,geometry,*,contact_evidence=None,check_before_group=False):
    p = np.asarray([xy[:2] if xy else [np.nan,np.nan] for xy in positions],dtype=float).reshape(-1,2)
    runs = segments(p,fps)
    valid = np.zeros(len(p),bool)
    for start,end in runs:
        valid[start:end+1]=True
    audit = []
    # An isolated detection cannot win a group and then leave it empty.
    if check_before_group:
        events = _remove_isolated(events,valid,audit)
    current,changes = flight.refine(events,positions,fps,pose,geometry,contact_evidence=contact_evidence)
    audit.extend(changes)
    # Flight can also reclassify a bounce as a return.
    kept = _remove_isolated(current,valid,audit)
    for _,end in runs:
        info = crossing(p,fps,pose,end)
        if not info:
            continue
        t = info['time_s']
        if any(abs(e['time_s']-t)<=.15+1e-9 for e in kept):
            continue
        j = info['frame']
        event = dict(id=f'gap-{j}',frame=j,time_s=t,kind='hit',side='near',
                     image_xy=info['estimate_xy'],estimated=True)
        kept.append(event)
        audit.append(info)
    return sorted(kept,key=lambda e:e['frame']),audit
