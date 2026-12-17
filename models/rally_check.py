"""Project player detections to the court and locate velocity changes in the ball track."""
from pathlib import Path
import hashlib
import os

import cv2
import numpy as np

D = Path(__file__).resolve().parent


def court(p,projection):
    z = projection @ np.array([*p, 1.])
    return z[:2] / z[2]


def people(net, frame, projection):
    padded = cv2.copyMakeBorder(frame,60,60,0,0,cv2.BORDER_CONSTANT,value=[114]*3)
    net.setInput(cv2.dnn.blobFromImage(padded,1/255.,(640,480),swapRB=True))
    out = net.forward()[0].T
    pred = []
    for x,y,w,h,conf in sorted(out[out[:,4]>.18,:5],key=lambda q:-q[4]):
        x,y,w,h = map(float,[x,y-60,w,h])
        u,v = court((x,y+h*.5),projection)
        if not (-.45<u<1.45 and -.28<v<1.28 and h>19):
            continue
        if not any(np.hypot(x-u,y-v)<h*.45 for u,v,*_ in pred):
            pred.append((x,y,w,h,float(conf)))
    return pred


def clean(raw, fps):
    xy = np.array([p[:2] if p else [np.nan]*2 for p in raw])
    ids = np.flatnonzero(np.isfinite(xy[:,0]))
    for a,b,c in sorted(zip(ids,ids[1:],ids[2:]),key=lambda trio:trio[2]-trio[0]):
        ref = xy[a] + (xy[c]-xy[a])*(b-a)/(c-a)
        if np.linalg.norm(xy[b]-ref)>max(16,4*(c-a)) and np.linalg.norm(xy[c]-xy[a])<26*(c-a):
            xy[b] = np.nan
    ok = np.flatnonzero(np.isfinite(xy[:,0]))
    aligned = xy.copy()
    for a,b in zip(ok,ok[1:]):
        if 1<b-a<=round(fps*.13)+1:
            aligned[a:b+1] = np.linspace(xy[a],xy[b],b-a+1)
    return xy, aligned


def person_net():
    weight = D/'yolov8n.onnx'
    if hashlib.sha256(weight.read_bytes()).hexdigest() != 'fa2c856b0effedce4f49fffd121f438247a64c8f633bf0e6d5e5960e869ccc5a':
        raise ValueError('Model digest mismatch: yolov8n.onnx')
    return cv2.dnn.readNetFromONNX(os.path.relpath(weight))


def detect_events(p, frames, fps, projection, *, detections=None):
    net = person_net() if detections is None else None
    w = round(fps*.20)
    peaks = {}
    for i in range(w,len(p)-w):
        if not np.isfinite(p[i-w:i+w+1]).all():
            continue
        before = np.polyfit(np.arange(w+1),p[i-w:i+1],1)[0]*fps/30
        after = np.polyfit(np.arange(w+1),p[i:i+w+1],1)[0]*fps/30
        change = float(np.linalg.norm(after-before))
        if change>3.3:
            peaks[i] = (change, before, after)
    events = []
    for i,(change,before,after) in peaks.items():
        if any(k!=i and abs(k-i)<w and v[0]>change for k,v in peaks.items()):
            continue
        # Inspect person proximity only at velocity changes. Do not use airborne
        # image coordinates as world positions.
        # A moving camera supplies the homography of the candidate frame.
        current = projection(i) if callable(projection) else projection
        boxes = people(net,frames[i],current) if detections is None else detections[i]
        near = [(np.linalg.norm(p[i]-[x,y])/h, y, conf) for x,y,_,h,conf in boxes]
        distance, y, conf = min(near, default=(np.inf,None,0))
        delta_y = after[1]-before[1]
        if distance<.95:
            side = "far" if y<160 else "near"
            window = np.arange(i-w//2, i+w//2+1)
            t = int(window[np.argmin(p[window,1]) if side=="far" else np.argmax(p[window,1])])
            events.append(dict(frame=t,kind="hit",side=side,person_conf=round(conf,3)))
        elif delta_y < -3.0:
            u,v = court(p[i],current)
            if -.1<u<1.1 and -.1<v<1.1:
                events.append(dict(frame=i,kind="bounce",court_uv=[round(float(u),4),round(float(v),4)]))
    kept = []
    last_hit = None
    for e in sorted(events, key=lambda a:a["frame"]):
        # In singles a single swing may produce several local maxima.
        # Keep the initial cue. Do not invent the other player's missing shot.
        if e["kind"] == "hit":
            if last_hit and last_hit["side"] == e["side"] and e["frame"]-last_hit["frame"]<.30*fps:
                continue
            last_hit = e
        e["time_s"] = round(e["frame"]/fps,3)
        e["image_xy"] = p[e["frame"]].tolist()
        kept.append(e)
    return kept
