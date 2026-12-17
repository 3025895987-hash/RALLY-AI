"""Run the two official racket models without using event labels or edits."""
import argparse
from pathlib import Path
import hashlib
import json
import time

import cv2
import torch

from network import NAMES, RacketPose, THRESHOLD, WEIGHTS

HERE = Path(__file__).resolve().parent
BATCH = 8


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(detector, video, dst, hashes, batch_size):
    video_hash = sha(video)
    desc = dict(source_sha256=video_hash, files=hashes, names=NAMES, box_threshold=THRESHOLD)
    if dst.exists():
        old = json.loads(dst.read_bytes())
        if not all(old[key] == val for key,val in desc.items()):
            raise ValueError('Changed input/model. Use a fresh output folder for ' + str(dst))
        print('verified cache', dst.name, len(old['frames']), flush=True)
        return
    started = time.perf_counter()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    predictions = []
    batch = []
    try:
        while True:
            ok, img = cap.read()
            if ok:
                h, w = img.shape[:2]
                batch.append(img)
            if len(batch) == batch_size or (not ok and batch):
                predictions.extend(detector.predict(batch))
                batch.clear()
                if len(predictions) % 400 == 0:
                    print(dst.stem, len(predictions), flush=True)
            if not ok:
                break
    finally:
        cap.release()
    if not predictions or not fps:
        raise ValueError(f'No frames in {video}')
    cached = video.with_name('.ball-cache.json')
    if cached.exists() and video.name == 'video.mp4':
        ball = json.loads(cached.read_bytes())
        assert ball['video'] == video_hash and len(ball['positions']) == len(predictions)
    result = dict(**desc, fps=fps, width=w, height=h, frames=predictions)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False),encoding='utf-8')
    tmp.replace(dst)
    print(dst.stem, 'frames', len(predictions), 'with racket', sum(map(bool,predictions)),
          'boxes', sum(map(len,predictions)), 'seconds', round(time.perf_counter()-started,2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batch',type=int,default=BATCH)
    ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    opt = ap.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    hashes = {f.name:sha(f) for f in [WEIGHTS/'det.npz',WEIGHTS/'pose.npz',HERE/'network.py',HERE/'infer.py']}
    expected = json.loads((WEIGHTS/'sha256.json').read_bytes())
    for filename in ('det.npz','pose.npz'):
        if hashes[filename] != expected[filename]:
            raise ValueError('Model digest mismatch: '+filename)
    model = RacketPose(device=opt.device)
    print(torch.__version__, opt.device, flush=True)
    run(model, opt.video, opt.output, hashes, opt.batch)
