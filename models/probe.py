"""Offline ball localisation trial. Network layout and BGR input convention per
https://github.com/yastrebksv/TennisProject (tracknet.py, ball_detector.py).
Use prepare, weights and detect in order. All frame indices start at zero.
"""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "tracknet_model.pt"
SHA256 = "c735bc1a1b13a35f179c6492f778ef4ebb9bffd512a96f4d970b32e076653076"
WIDTH, HEIGHT = 640, 360


def prepare(stem):
    import cv2
    cap = cv2.VideoCapture(str(HERE / (stem + ".mp4")))
    if not cap.isOpened():
        raise ValueError(stem)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    shape = (n, HEIGHT, WIDTH, 3)
    frames = np.lib.format.open_memmap(HERE / (stem + ".npy"), mode="w+", dtype=np.uint8, shape=shape)
    diffs = []
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            raise EOFError(i)
        frames[i] = cv2.resize(frame, (WIDTH, HEIGHT))
        if i:
            diffs.append(round(float(cv2.absdiff(frames[i], frames[i-1]).mean()), 3))
    cap.release()
    frames.flush()
    data = dict(fps=fps, count=n, duration=n/fps, source_shape=frame.shape, diff_to_previous=[None]+diffs)
    (HERE / (stem + ".json")).write_text(json.dumps(data), encoding="utf-8")
    print(stem, fps, n, "frames, adjacent mean absolute differences", np.percentile(diffs, [0,10,20,50,100]))


def convert_weights():
    import torch
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Weight file incomplete or incorrect")
    tensors = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    np.savez(HERE / "tracknet.npz", **{key: t.numpy() for key, t in tensors.items()})
    print("Verified", len(tensors), "tensors", list(tensors)[:6])


def model(device):
    import torch
    import torch.nn as nn
    from collections import OrderedDict
    layers = OrderedDict()
    channels = [9, 64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 256, 256, 256, 128, 128, 64, 64, 256]
    for i, (cin, cout) in enumerate(zip(channels, channels[1:]), 1):
        layers[f"conv{i}"] = nn.Sequential(
            OrderedDict(block=nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1),
                                             nn.ReLU(inplace=True), nn.BatchNorm2d(cout))))
        if i in (2, 4, 7):
            layers[f"pool{i}"] = nn.MaxPool2d(2)
        if i in (10, 13, 15):
            layers[f"up{i}"] = nn.Upsample(scale_factor=2, mode="nearest")
    net = nn.Sequential(layers)
    with np.load(HERE / "tracknet.npz", allow_pickle=False) as source:
        net.load_state_dict({k:torch.from_numpy(source[k]) for k in source.files})
    return net.eval().to(device=device, memory_format=torch.channels_last)


def detect(stems):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.__version__, device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    net = model(device)
    with torch.inference_mode():
        for stem in stems:
            frames = np.load(HERE / (stem + ".npy"), mmap_mode="r")
            start = perf_counter()
            mapping = [None, None]
            for i in range(2, len(frames)):
                batch = np.concatenate([frames[i], frames[i-1], frames[i-2]], axis=-1)
                data = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
                logits = net(data.permute(2, 0, 1).unsqueeze(0) / 255.)
                # The background is class 0. Keep all non-background pixels
                # so that the downstream analysis can reject ambiguous blobs.
                mask = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
                yy, xx = np.where(mask > 0)
                if 2 <= len(xx) < 300:
                    x, y = float(np.median(xx)), float(np.median(yy))
                    compact = float(np.median(np.hypot(xx-x, yy-y))) < 6
                    mapping.append([x, y, len(xx)] if compact else None)
                else:
                    mapping.append(None)
            result = dict(device=device, seconds=round(perf_counter()-start, 3),
                          size=[WIDTH, HEIGHT], positions=mapping,
                          candidates=sum(v is not None for v in mapping), evaluated=len(mapping)-2)
            (HERE / (stem + "-detections.json")).write_text(json.dumps(result), encoding="utf-8")
            print(stem, {k:v for k,v in result.items() if k!="positions"}, flush=True)


if __name__ == "__main__":
    command, *videos = sys.argv[1:]
    if command == "prepare":
        for video in videos:
            prepare(video)
    elif command == "weights":
        convert_weights()
    elif command == "detect":
        detect(videos)
    else:
        raise SystemExit("Use prepare <stems...>, weights or detect <stems...>")
