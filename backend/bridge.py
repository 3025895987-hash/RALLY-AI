"""Small process boundary for the existing, separate cv2 and PyTorch runtimes.

The parent launches this script with cwd set to the original model directory.
Every output filename passed to the research scripts is absolute and job-local.
"""
import json
from pathlib import Path
import sys

import numpy as np


def track(work):
    import probe
    if __package__:
        from .fast_track import track as fast_track
    else:
        from fast_track import track as fast_track
    if fast_track(work, probe):
        return
    frames = np.load(work / "frames.npy", mmap_mode="r")
    positions = [None, None]

    def clips():
        # The unchanged three-frame predictor needs both preceding frames at
        # every block boundary. There is no temporal model state between calls.
        with (work / "completed").open("wb", buffering=0) as progress:
            for part, i in enumerate(range(2, len(frames), 48)):
                # On Windows the detector still holds the previous mmap while
                # asking for its next input. Alternate the two scratch files.
                stem = work / f"part{part % 2}"
                block = frames[i - 2:i + 48]
                np.save(stem.with_suffix(".npy"), block)
                yield str(stem)
                batch = json.loads(Path(f"{stem}-detections.json").read_text())["positions"][2:]
                if len(batch) != len(block) - 2:
                    raise RuntimeError("Missing frames in inference output")
                positions.extend(batch)
                progress.write(b"." * len(batch))

    probe.detect(clips())
    (work / "track.json").write_text(json.dumps(positions))


def _save_image(work, name, pixels):
    import cv2
    ok, image = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if ok:
        (work / name).write_bytes(image.tobytes())
    return ok


def thumbnails(work, events, projection):
    import cv2
    import rally_check as rc

    def save(name, pixels):
        if not _save_image(work, name, pixels):
            raise RuntimeError("Could not encode thumbnail")

    # Only real clips feed these thumbnails. Pick an existing player detection
    # at a visible hit, with a half-court photo as fallback if no box exists.
    video = cv2.VideoCapture(str(work / "frames.mp4"))
    try:
        net = cv2.dnn.readNetFromONNX("yolov8n.onnx")
        best = {}
        hits = [e for e in events if e["kind"] == "hit"]
        targets = sorted({e["frame"] for e in sorted(hits, key=lambda e: -e["person_conf"])[:8]})
        if not targets:
            targets = [int(video.get(cv2.CAP_PROP_FRAME_COUNT)) // 2]
        cover = None
        for index in targets:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = video.read()
            if not ok:
                continue
            if cover is None:
                cover = frame
                cover_frame = index
                save("cover.jpg", cover)
            ih, iw = frame.shape[:2]
            plane = projection(index) if callable(projection) else projection
            detections = rc.people(net, cv2.resize(frame, (640, 360)), plane)
            for x, y, bw, bh, confidence in detections:
                side = "far" if y < 160 else "near"
                if side in best and best[side] >= confidence:
                    continue
                radius = max(bw, bh) * 0.86
                x1, x2 = max(0, int((x - radius) * iw / 640)), min(iw, int((x + radius) * iw / 640))
                y1, y2 = max(0, int((y - radius) * ih / 360)), min(ih, int((y + radius) * ih / 360))
                if x2 > x1 and y2 > y1:
                    save(side + ".jpg", frame[y1:y2, x1:x2])
                    best[side] = confidence
        if cover is None:
            raise RuntimeError("Could not decode playback")
        split = cover.shape[0] // 2
        if "near" not in best:
            save("near.jpg", cover[split:])
        if "far" not in best:
            save("far.jpg", cover[:split])
        return cover_frame
    finally:
        video.release()


def _calibrate(request, frames, fps):
    if isinstance(request, list):
        return request, {}, False
    from backend.court import estimate
    fit = estimate(frames, fps)
    if fit is None:
        return request["fallback"], {}, False
    return fit["corners"], fit.get("frames", {}), True


def _projection(corners, moving):
    import cv2
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])

    def plane_at(index):
        points = moving[str(index)] if moving else corners
        return cv2.getPerspectiveTransform(np.float32(points), unit)

    return plane_at if moving else plane_at(0)


def players(work):
    """Only the frames and the camera are needed for per-frame person boxes."""
    import cv2
    import rally_check as rc

    frames = np.load(work / "frames.npy", mmap_mode="r")
    fps = json.loads((work / "frames.json").read_text())["fps"]
    request = json.loads((work / "corners.json").read_text())
    corners, moving, automatic = _calibrate(request, frames, fps)
    detections = None
    if automatic or isinstance(request, list) or (work / "enrich").exists():
        projection = _projection(corners, moving)
        # Older external model directories only expose people() and detect_events().
        net = rc.person_net() if hasattr(rc, "person_net") else cv2.dnn.readNetFromONNX("yolov8n.onnx")
        detections = []
        with (work / "player-frames").open("wb", buffering=0) as counter:
            for i, frame in enumerate(frames):
                plane = projection(i) if callable(projection) else projection
                detections.append(rc.people(net, frame, plane))
                if (i + 1) % 12 == 0 or i + 1 == len(frames):
                    counter.write(b"." * (i + 1 - counter.tell()))
    # JSON round-trips Python floats without quantizing any box or corner.
    data = [corners, moving, automatic, detections]
    (work / "players.json").write_text(json.dumps(data, allow_nan=False))


def events(work):
    import rally_check as rc
    from backend import movement
    frames = np.load(work / "frames.npy", mmap_mode="r")
    fps = json.loads((work / "frames.json").read_text())["fps"]
    raw = json.loads((work / "track.json").read_text())
    request = json.loads((work / "corners.json").read_text())
    precomputed = work / "players.json"
    detections = None
    if precomputed.exists():
        corners, moving, automatic, detections = json.loads(precomputed.read_bytes())
        if detections is not None and len(detections) != len(frames):
            raise ValueError("Person detections do not match playback")
    else:
        corners, moving, automatic = _calibrate(request, frames, fps)
    projection = _projection(corners, moving)
    _, aligned = rc.clean(raw, fps)
    if detections is not None and hasattr(rc, "person_net"):
        found = rc.detect_events(aligned, frames, fps, projection, detections=detections)
    else:
        found = rc.detect_events(aligned, frames, fps, projection)
    enriched = (work / "enrich").exists()
    if not enriched and not any(e["kind"] == "hit" for e in found):
        _save_image(work, "cover.jpg", frames[len(frames) // 2])
        sys.exit(42)
    for i, event in enumerate(found):
        event["id"] = f"e{event['frame']}-{i}"
    cover_frame = thumbnails(work, found, projection)
    result = {"duration": len(frames) / fps, "fps": fps, "events": found,
              "positions": [xy.tolist() if np.isfinite(xy).all() else None for xy in aligned]}
    # A fallback outline is good enough to review a ball, not to scale metres.
    calibrated = automatic or isinstance(request, list)
    if enriched:
        result["_tracks"] = []
        result["_cuts"] = []
    if calibrated or enriched:
        options = dict(hits=found, tracks=result.get("_tracks"), cuts=result.get("_cuts"))
        if detections is None:
            with (work / "player-frames").open("wb", buffering=0) as counter:
                def report(done):
                    delta = done - counter.tell()
                    if delta >= 12 or done == len(frames):
                        counter.write(b"." * delta)

                metrics = movement.measure(frames, fps, projection, moving, on_progress=report, **options)
        else:
            metrics = movement.measure(frames, fps, projection, moving, detections=detections, **options)
        if calibrated:
            result.update(metrics)
    if automatic:
        # The calibration editor overlays its outline on cover.jpg. Keep only
        # event and reference frames in the report, even on long moving clips.
        result.update(calibration="auto", cover_frame=cover_frame,
                      corners=moving[str(cover_frame)] if moving else corners)
        if moving:
            indices = {0, cover_frame, len(frames) - 1} | {e["frame"] for e in found}
            if enriched:
                indices = range(len(frames))
            result["court_frames"] = {str(i): moving[str(i)] for i in sorted(indices)}
    (work / "result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    sys.path.insert(1, str(Path.cwd()))
    import probe
    step, directory = sys.argv[1:]
    work = Path(directory)
    if step == "prepare":
        probe.prepare(str(work / "frames"))
    elif step == "track":
        track(work)
    elif step in ("players", "events"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        if step == "players":
            players(work)
        else:
            events(work)
    else:
        sys.exit(2)
