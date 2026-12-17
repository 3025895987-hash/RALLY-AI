"""Unrestricted same-frame racket contact. No velocity, tracking or cooldown gates."""
import math
import cv2
import numpy as np

NAMES = ['top','bottom','handle','left','right']


def measure(box, point, scale):
    xy = np.asarray(box['points'],dtype=float)[:,:2]*scale
    top,bottom,handle,left,right = xy
    length = max(np.linalg.norm(top-bottom),np.linalg.norm(left-right))
    face = cv2.convexHull(xy[[0,1,3,4]].astype('float32'))
    gap = max(0.,-cv2.pointPolygonTest(face,tuple(map(float,point)),True))
    # Keep v1's definition of what it means for the ball to touch the face.
    margin = 3. + .25*float(length)
    if gap <= margin:
        return dict(side='far' if handle[1]<160 else 'near', gap_px=gap, margin_px=margin,
                    score=box['score'], center_px=float(np.linalg.norm(xy[[0,1,3,4]].mean(axis=0)-point)))


def contacts(positions, fps, pose):
    if len(positions)!=len(pose['frames']) or not math.isclose(fps,pose['fps'],rel_tol=1e-5):
        raise ValueError('Racket and ball timelines differ')
    if pose['names']!=NAMES:
        raise ValueError('Unexpected point order')
    scale = np.array([640/pose['width'],360/pose['height']])
    hits=[]
    for i,(p,boxes) in enumerate(zip(positions,pose['frames'])):
        if p is None:
            continue
        for n,box in enumerate(boxes):
            info=measure(box,p[:2],scale)
            if info is not None:
                hits.append(dict(frame=i, proposal=n, **info))
    return hits


def strongest_frame(hits):
    # One tracked ball. Ties between overlapping face proposals go to higher score.
    return min(hits,key=lambda h:(h['gap_px']/h['margin_px'],-h['score'],h['center_px']))


def apply(events,positions,fps,hits,mode='open'):
    if mode not in ('raw','open','only','each'):
        raise ValueError(mode)
    kept = [e for e in events if mode!='only' or e['kind']!='hit']
    frames={}
    for h in hits:
        frames.setdefault(h['frame'],[]).append(h)
    runs=[]
    if mode=='each':
        runs=[[h] for h in hits]
    else:
        for i,options in sorted(frames.items()):
            h=strongest_frame(options)
            if (mode!='raw' and runs and runs[-1][-1]['frame']+1==i
                    and runs[-1][-1]['side']==h['side']):
                runs[-1].append(h)
            else:
                runs.append([h])
    audit=[]
    for run in runs:
        first,last=run[0]['frame'],run[-1]['frame']
        h=strongest_frame(run)
        i=h['frame']
        row=dict(first=first,last=last,**h)
        # Only coalesce the exact same-side hit inside an unbroken contact.
        # A prior hit one frame outside it cannot suppress the new event.
        old = next((e for e in events if e['kind']=='hit' and e['side']==h['side']
                    and first<=e['frame']<=last),None) if mode=='open' else None
        if old is None:
            key=f"face-{i}-{h['proposal']}"
            kept.append(dict(id=key,frame=i,kind='hit',side=h['side'],time_s=round(i/fps,3),
                             image_xy=list(positions[i][:2])))
            row['added']=key
        else:
            row['shared_frame']=old['frame']
        audit.append(row)
    return sorted(kept,key=lambda e:e['frame']),audit


def augment(events,positions,fps,pose,mode='open'):
    return apply(events,positions,fps,contacts(positions,fps,pose),mode)
