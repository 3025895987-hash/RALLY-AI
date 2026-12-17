"""Media validation, calibration and optional end-to-end inference."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from unittest.mock import patch

import numpy as np
import pytest

from . import adapter, bridge, contact_review, ordered, store
from models import rally_check


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "hardcourt-singles.mp4"


def quiet(*_):
    pass


def black_clip(path):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=black:s=640x360:r=24:d=1", "-f", "mp4", str(path)], check=True, timeout=20)


def test_broken_input(tmp_path):
    source = tmp_path / "input.bin"
    for body in (b"", b"not a video"):
        source.write_bytes(body)
        with pytest.raises(ValueError, match="视频|录像"):
            adapter.analyze(tmp_path, quiet)
        assert not (tmp_path / "video.mp4").exists()


def test_limits(tmp_path):
    shutil.copyfile(EXAMPLE, tmp_path / "input.bin")
    with patch.dict(os.environ, RALLY_MAX_SECONDS="2"), pytest.raises(ValueError, match="时长"):
        adapter.analyze(tmp_path, quiet)
    with patch.dict(os.environ, RALLY_MAX_FRAMES="100"), pytest.raises(ValueError, match="帧"):
        adapter.analyze(tmp_path, quiet)
    with patch("shutil.disk_usage", return_value=shutil.disk_usage(tmp_path)._replace(free=1)):
        with pytest.raises(ValueError, match="空间"):
            adapter.analyze(tmp_path, quiet)
    with pytest.raises(ValueError, match="四角"):
        adapter.analyze(tmp_path, quiet, [[1, 1]] * 4)


def test_uploads_request_automatic_calibration_unless_manually_marked(tmp_path, monkeypatch):
    """Inspect the request sent to the detector for both real and blank video bytes."""
    source = tmp_path / "input.bin"
    monkeypatch.setattr(adapter, "MODELS", tmp_path)
    for name in ("probe.py", "rally_check.py", "tracknet.npz", "yolov8n.onnx"):
        (tmp_path / name).touch()
    requests = []

    def inspect(source, video, fps, progress):
        request = json.loads((video.parent / "corners.json").read_bytes())
        requests.append((fps, request))
        raise InterruptedError

    monkeypatch.setattr(adapter, "_video", inspect)
    shutil.copyfile(EXAMPLE, source)
    with pytest.raises(InterruptedError):
        adapter.analyze(tmp_path, quiet)
    black_clip(tmp_path / "black.mp4")
    shutil.copyfile(tmp_path / "black.mp4", source)
    with pytest.raises(InterruptedError):
        adapter.analyze(tmp_path, quiet)
    corners = [[220, 100], [420, 100], [470, 280], [170, 280]]
    with pytest.raises(InterruptedError):
        adapter.analyze(tmp_path, quiet, corners)
    assert requests == [(25, {"fallback": adapter._DEFAULT}), (24, {"fallback": adapter._DEFAULT}),
                        (24, corners)]
    assert not list(tmp_path.glob(".work-*"))


def test_real_recording_decodes_and_fits_court(tmp_path):
    fps, count = adapter._metadata(EXAMPLE, quiet)
    assert fps == 25 and count == 1539
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(EXAMPLE),
                    "-t", "2", "-c", "copy", str(clip)], check=True, timeout=15)
    adapter._video(clip, tmp_path / "frames.mp4", fps, quiet)
    fps, count = adapter._metadata(tmp_path / "frames.mp4", quiet)
    adapter._script("prepare", tmp_path, 30, quiet, count)
    frames = np.load(tmp_path / "frames.npy")
    assert frames.shape == (count, 360, 640, 3)
    assert np.any(frames[0] != frames[-1])
    corners, _, automatic = bridge._calibrate({"fallback": adapter._DEFAULT}, frames, fps)
    assert automatic and corners != adapter._DEFAULT
    assert adapter._validated(corners) == corners


def test_blank_recording_with_no_observations_produces_no_events(tmp_path):
    black_clip(tmp_path / "frames.mp4")
    fps, count = adapter._metadata(tmp_path / "frames.mp4", quiet)
    adapter._script("prepare", tmp_path, 30, quiet, count)
    frames = np.load(tmp_path / "frames.npy")
    assert count == len(frames) == 24
    assert not frames.any()
    corners, moving, automatic = bridge._calibrate({"fallback": adapter._DEFAULT}, frames, fps)
    assert not automatic
    empty = [None] * count
    _, track = rally_check.clean(empty, fps)
    plane = bridge._projection(corners, moving)
    events = rally_check.detect_events(track, frames, fps, plane, detections=[[] for _ in frames])
    assert not events
    pose = dict(names=ordered.NAMES, frames=[[] for _ in frames], fps=fps, width=640, height=360)
    result = dict(fps=fps, positions=empty, events=events, calibration="estimated", corners=corners,
                  _cuts=[], _tracks=[{} for _ in frames])
    with pytest.raises(ValueError, match="未识别到击球"):
        contact_review.finalize(result, pose, raw=empty, video=tmp_path / "frames.mp4")


def test_shutdown_reaps_worker(tmp_path):
    stop = threading.Event()
    workers = []
    popen = subprocess.Popen

    def capture(*args, **kwargs):
        child = popen(*args, **kwargs)
        workers.append(child)
        return child

    def progress(*_):
        pass

    progress.stopping = stop
    args = [sys.executable, "-B", "-c", "import time; time.sleep(20)", str(tmp_path)]
    with patch.object(subprocess, "Popen", capture), pytest.raises(InterruptedError):
        adapter._run(args, 5, progress, poll=stop.set)
    assert workers and all(child.poll() is not None for child in workers)


def test_phone_mov_rotation_and_audio(tmp_path):
    if "libx265" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True):
        pytest.skip("FFmpeg build has no HEVC encoder")
    portrait = tmp_path / "portrait.mov"
    source, video = tmp_path / "input.bin", tmp_path / "video.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(EXAMPLE),
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=1", "-t", "1",
                    "-vf", "transpose=clock", "-c:v", "libx265", "-preset", "ultrafast", "-crf", "17",
                    "-x265-params", "log-level=error", "-tag:v", "hvc1", "-c:a", "aac", str(portrait)],
                   check=True, timeout=45)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-display_rotation", "90",
                    "-i", str(portrait), "-c", "copy", "-f", "mov", str(source)],
                   check=True, timeout=15)
    adapter._video(source, video, adapter._metadata(source, quiet)[0], quiet)
    output = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]))
    stream, audio = output["streams"]
    assert (stream["codec_name"], stream["width"], stream["height"], stream["pix_fmt"]) == (
        "h264", 1280, 720, "yuv420p")
    assert audio["codec_name"] == "aac"


@pytest.mark.skipif(os.getenv("RALLY_TEST_INFERENCE") != "1",
                    reason="Set RALLY_TEST_INFERENCE=1 after installing the model weights")
@pytest.mark.parametrize("blank", [False, True], ids=["recording", "black"])
def test_inference(tmp_path, blank):
    """Run the website analyzer in a fresh folder without any prior detector output."""
    source = tmp_path / "input.bin"
    if blank:
        black_clip(source)
        with pytest.raises(ValueError, match="未识别到击球"):
            store.provider()(tmp_path, quiet)
        assert (tmp_path / "cover.jpg").stat().st_size > 0
        return
    shutil.copyfile(EXAMPLE, source)
    progress = []
    result = store.provider()(tmp_path, lambda n, _: progress.append(n))
    fps, count = adapter._metadata(source, quiet)
    assert result["calibration"] == "auto"
    assert result["duration"] == pytest.approx(count / fps)
    assert len(result["positions"]) == count and any(result["positions"])
    assert progress == sorted(progress) and progress[-1] == 98
    assert result["racket_frames"] and all(0 <= int(i) < count for i in result["racket_frames"])
    assert all(0 <= e["frame"] < count for e in result["events"])
    hits = {e["id"]: e for e in result["events"] if e["kind"] == "hit"}
    assert {h["side"] for h in hits.values()} == {"near", "far"}
    links = [e for e in result["events"] if e.get("shot_id")]
    assert links and len({e["shot_id"] for e in links}) == len(links)
    assert all(e["time_s"] > hits[e["shot_id"]]["time_s"] for e in links)
    for side in ("near", "far"):
        assert 0 < result["distance"][side] < 6 * result["duration"]
        assert 0 < result["active_seconds"][side] <= result["tracked_seconds"][side]
        assert result["tracked_seconds"][side] <= result["duration"] + .001
    for filename in ("cover.jpg", "near.jpg", "far.jpg", "video.mp4"):
        assert (tmp_path / filename).stat().st_size > 0
    assert not list(tmp_path.rglob("*.npy"))
