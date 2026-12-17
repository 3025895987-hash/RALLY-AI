"""TrackNet fast path. Batch transfers, never the model's forward pass."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


# Only replace detect() for the reviewed implementation. A custom RALLY_MODEL_DIR
# may change decoding, temporal order or the foreground test in its probe.py.
_PROBE = "8b588fc537f924d1db51cc0a1cc2d6f0e0360bd22bff791d48fa2c355ab8d778"
_BLOCK = 12


def supported(probe):
    if os.getenv("RALLY_FAST_TRACK") == "0":
        return False
    source = Path(probe.__file__).read_bytes().replace(b"\r\n", b"\n")
    return sha256(source).hexdigest() == _PROBE


def _position(mask):
    # Keep the original pixel count, NumPy median, and strict radius criterion.
    yy, xx = np.where(mask > 0)
    if 2 <= len(xx) < 300:
        x, y = float(np.median(xx)), float(np.median(yy))
        if float(np.median(np.hypot(xx - x, yy - y))) < 6:
            return [x, y, len(xx)]
    return None


def _masks(net, block):
    import torch

    # Match probe.detect's exact channels-last tensor shape, normalization and
    # argmax tie behavior. Larger model batches can select different convolution
    # kernels and move a foreground boundary by one pixel.
    masks = []
    for i in range(2, len(block)):
        batch = torch.cat((block[i], block[i - 1], block[i - 2]), dim=-1)
        data = batch.to(dtype=torch.float32)
        logits = net(data.permute(2, 0, 1).unsqueeze(0) / 255.)
        masks.append(logits.argmax(1)[0].to(torch.uint8))
        del logits
    return torch.stack(masks).cpu().numpy()


def track(work, probe, *, model=None):
    """Return False for the original CPU, custom-probe or explicitly disabled path."""
    if not supported(probe):
        return False
    import torch
    if not torch.cuda.is_available():
        return False
    net = model if model is not None else probe.model("cuda")
    # Keep the shared frame file read-only. Only the active block needs a
    # writable host buffer for torch.from_numpy, even for long recordings.
    frames = np.load(work / "frames.npy", mmap_mode="r")
    positions = [None, None]
    with torch.inference_mode(), (work / "completed").open("wb", buffering=0) as progress:
        for start in range(2, len(frames), _BLOCK):
            # Include two history frames at every boundary, even for a 1-frame tail.
            host = frames[start - 2:start + _BLOCK].copy()
            block = torch.from_numpy(host).to(device="cuda")
            masks = _masks(net, block)
            positions.extend(_position(mask) for mask in masks)
            progress.write(b"." * len(masks))
    if len(positions) != len(frames):
        raise RuntimeError("Missing frames in inference output")
    (work / "track.json").write_text(json.dumps(positions))
    return True
