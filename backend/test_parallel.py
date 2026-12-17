"""Exercise both scheduling and the per-frame handoff without a GPU."""
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from backend import adapter, bridge


def test_overlap_and_join_before_events(tmp_path, monkeypatch):
    monkeypatch.setenv("RALLY_PARALLEL", "1")
    progress = []
    entered = {"track": threading.Event(), "players": threading.Event()}

    def worker(phase, work, timeout, notify, count):
        if phase == "events":
            assert (work / "completed").stat().st_size == count - 2
            assert (work / "player-frames").stat().st_size == count
            return False  # Preserve the no-hit signal.
        entered[phase].set()
        assert all(event.wait(2) for event in entered.values())
        assert not notify.warm
        notify(97, "worker-only")
        if phase == "track":
            (work / "completed").write_bytes(b"." * (count - 2))
        else:
            (work / "player-frames").write_bytes(b"." * count)

    monkeypatch.setattr(adapter, "_script", worker)
    assert not adapter._detect(tmp_path, lambda p, _: progress.append(p), 31, None, "estimated")
    assert progress == sorted(progress)
    assert progress[0] == 16 and progress[-2:] == [83, 84]


@pytest.mark.parametrize("stopped", ["track", "players", "shutdown"])
def test_failure_stops_sibling_before_return(tmp_path, monkeypatch, stopped):
    monkeypatch.setenv("RALLY_PARALLEL", "1")
    exited = set()
    entered = {"track": threading.Event(), "players": threading.Event()}

    def progress(*args):
        pass

    progress.stopping = threading.Event()

    def worker(phase, work, timeout, notify, count):
        assert notify.warm
        entered[phase].set()
        assert all(event.wait(2) for event in entered.values())
        if phase == stopped:
            raise ValueError("detector")
        if stopped == "shutdown":
            progress.stopping.set()
        if notify.stopping.wait(2):
            exited.add(phase)
        adapter._check_stop(notify)

    monkeypatch.setattr(adapter, "_script", worker)
    with pytest.raises(InterruptedError if stopped == "shutdown" else ValueError):
        adapter._detect(tmp_path, progress, 30, None, "manual")
    assert exited == set(entered) - {stopped}
    assert progress.stopping.is_set() == (stopped == "shutdown")


@pytest.mark.parametrize("cached", [True, False])
def test_serial_and_track_cache_paths(tmp_path, monkeypatch, cached):
    monkeypatch.setenv("RALLY_PARALLEL", "1" if cached else "0")
    phases = []

    def worker(phase, *args):
        phases.append(phase)
        return True

    monkeypatch.setattr(adapter, "_script", worker)
    raw = [None] * 21 if cached else None
    assert adapter._detect(tmp_path, lambda *_: None, 21, raw, "manual")
    assert phases == (["events"] if cached else ["track", "events"])
    if cached:
        assert json.loads((tmp_path / "track.json").read_bytes()) == raw


@pytest.mark.parametrize("legacy", [True, False])
def test_shared_boxes_match_serial_hit_cut_and_movement(tmp_path, monkeypatch, legacy):
    # Use the project's actual event rules, but synthesize the tracking inputs.
    model_dir = adapter.MODELS
    monkeypatch.syspath_prepend(str(model_dir))
    with patch.dict(sys.modules):
        sys.modules.pop("rally_check", None)
        import rally_check as rc
    monkeypatch.setitem(sys.modules, "rally_check", rc)

    frames = np.zeros((21, 36, 64, 3), dtype=np.uint8)
    frames[11:] = 160
    frames[:, 0, 0, 0] = np.arange(len(frames))
    np.save(tmp_path / "frames.npy", frames)
    (tmp_path / "frames.json").write_text('{"fps": 10}')
    (tmp_path / "corners.json").write_text(json.dumps({"fallback": adapter._DEFAULT}))
    track = [[320, 210 - 15 * abs(i % 10 - 5)] for i in range(21)]
    (tmp_path / "track.json").write_text(json.dumps(track))
    (tmp_path / "enrich").touch()
    by_frame = {str(i): [[x + 3 * i, y] for x, y in
                         [(100, 100), (500, 100), (500, 300), (100, 300)]]
                for i in range(len(frames))}
    monkeypatch.setattr(bridge, "_calibrate", lambda *_: (by_frame["0"], by_frame, True))
    monkeypatch.setattr(bridge, "thumbnails", lambda *_: 5)
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: None)
    monkeypatch.setattr(rc, "person_net", lambda: None)
    seen = []

    def people(net, frame, plane):
        i = int(frame[0, 0, 0])
        seen.append(i)
        assert rc.court((320, 210), plane)[0] == pytest.approx((220 - 3 * i) / 400)
        x = 305 if i < 11 else 200
        return [(x + 3 * i, 210, 40, 70, .90123456789), (240 + i * 3, 106, 21, 45, .8)]

    monkeypatch.setattr(rc, "people", people)
    if legacy:
        def old_events(points, frames, fps, projection):
            return rc.detect_events(points, frames, fps, projection)

        old = SimpleNamespace(people=people, clean=rc.clean, court=rc.court, detect_events=old_events)
        monkeypatch.setitem(sys.modules, "rally_check", old)

    bridge.events(tmp_path)
    expected = (tmp_path / "result.json").read_bytes()
    result = json.loads(expected)
    assert [e["kind"] for e in result["events"]] == ["hit", "bounce"]
    assert result["_cuts"] == [11] and len(result["_tracks"]) == len(frames)
    assert result["active_seconds"]["near"] > 0
    seen.clear()
    bridge.players(tmp_path)
    assert (tmp_path / "player-frames").stat().st_size == len(frames)
    assert seen == list(range(len(frames)))
    seen.clear()
    bridge.events(tmp_path)
    assert seen == ([5, 10, 15] if legacy else [])
    assert (tmp_path / "result.json").read_bytes() == expected
