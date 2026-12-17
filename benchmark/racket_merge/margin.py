"""Optional wider same-frame contact. The swept-face tolerance for gaps is unchanged."""
import math

import cv2
import numpy as np

from ..racket_open import contact
from . import continuity, provider


def distance(box, point, scale):
    xy = np.asarray(box['points'],dtype=float)[:,:2]*scale
    face = xy[[0,1,3,4]]
    size = max(np.linalg.norm(xy[0]-xy[1]),np.linalg.norm(xy[3]-xy[4]))
    gap = max(0.,-cv2.pointPolygonTest(cv2.convexHull(face.astype('float32')),tuple(map(float,point)),True))
    return dict(side='far' if xy[2,1]<160 else 'near',gap_px=gap,margin_px=3.+.25*float(size),
                score=box['score'],center_px=float(np.linalg.norm(face.mean(axis=0)-point)))


def candidates(positions,fps,pose,extra_px):
    if (pose['names']!=contact.NAMES or len(positions)!=len(pose['frames'])
            or not math.isclose(fps,pose['fps'],rel_tol=1e-5)):
        raise ValueError('Racket and ball data do not align')
    scale = np.array([640/pose['width'],360/pose['height']])
    matches = []
    for i,(point,boxes) in enumerate(zip(positions,pose['frames'])):
        if point is None:
            continue
        for n,box in enumerate(boxes):
            data = distance(box,point[:2],scale)
            data['margin_px'] += extra_px
            if data['gap_px'] <= data['margin_px']:
                matches.append(dict(frame=i,proposal=n,**data))
    return matches


def replay(before,positions,pose,extra_px,*,check_before_group=False):
    fps = before['fps']
    # The merge-only provider preserves every original event. Reuse its GPU
    # output, replacing the face proposals instead of stacking both tolerances.
    original = [e for e in before['events'] if not e['id'].startswith('face-')]
    evidence = candidates(positions,fps,pose,extra_px)
    opened,_ = contact.apply(original,positions,fps,evidence,mode='open')
    merged,pairs = provider.merge(opened)
    events,edits = continuity.refine(merged,positions,fps,pose,before,contact_evidence=evidence,
                                     check_before_group=check_before_group)
    return events,dict(merged=pairs,changes=edits)
