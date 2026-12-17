"""Exercise the real upload queue, stage invalidation and publication with small fake detectors."""
import json
from pathlib import Path
import sqlite3

import pytest
from fastapi.testclient import TestClient

from . import adapter, analysis_cache as cache, engine, ordered, server
from .test_server import upload, wait_for


ALL = ["video", "prepare", "track", "events", "pose"]
CORNERS = [[241, 100], [400, 100], [470, 290], [165, 290]]
PROFILE = "backend.mix_upload:analyze"


@pytest.fixture
def calls(tmp_path, monkeypatch):
    monkeypatch.setenv("RALLY_PARALLEL", "0")
    monkeypatch.setenv("RALLY_WARM_SECONDS", "0")
    monkeypatch.setenv("RALLY_ANALYSIS_CACHE", "1")
    monkeypatch.setattr(adapter, "MODELS", tmp_path)
    monkeypatch.setattr(cache, "WEIGHTS", tmp_path)
    monkeypatch.setattr(cache.shutil, "which", lambda name: str(tmp_path / name))
    for name in ("ffmpeg", "ffprobe", "probe.py", "tracknet.npz", "yolov8n.onnx", "rally_check.py",
                 "det.npz", "pose.npz", "sha256.json"):
        (tmp_path / name).write_bytes(name.encode())
    seen = []

    def video(source, output, *args):
        seen.append("video")
        output.write_bytes(b"playback-" + source.read_bytes())

    def script(phase, work, timeout, progress, count):
        seen.append(phase)
        if phase == "track":
            raw = [None, None] + [[230, 165, 3] for _ in range(count - 2)]
            (work / "track.json").write_text(json.dumps(raw))
        if phase == "events":
            for name in cache.IMAGES:
                (work / name).write_bytes(name.encode())
            raw = json.loads((work / "track.json").read_bytes())
            assert raw[6] == [230, 165, 3]
            hit = dict(id="h", kind="hit", side="near", frame=6, time_s=.24, image_xy=[230, 165])
            data = dict(duration=1.2, fps=25, positions=[p[:2] if p else None for p in raw], events=[hit])
            if (work / "enrich").exists():
                data.update(_tracks=[{} for _ in raw], _cuts=[])
            (work / "result.json").write_text(json.dumps(data))
        return True

    def run(kind, args, *rest, **kwargs):
        assert kind == "racket"
        assert args[-2] == "--output" and "--video" in args
        seen.append("pose")
        video = Path(args[args.index("--video") + 1])
        pose = dict(names=ordered.NAMES, frames=[[] for _ in range(30)], width=640, height=360, fps=25,
                    source_sha256=adapter._digest(video))
        Path(args[-1]).write_text(json.dumps(pose))

    monkeypatch.setattr(adapter, "_metadata", lambda *args: (25, 30))
    monkeypatch.setattr(adapter, "_video", video)
    monkeypatch.setattr(adapter, "_script", script)
    monkeypatch.setattr(engine, "run", run)
    return seen


def submit(client, key, body=b"same content"):
    job = upload(client, key=key, filename=key + ".mp4", body=body).json()
    path = "/api/jobs/" + job["id"]
    wait_for(client, path)
    return path


def folder(root, path):
    return root / path.rsplit("/", 1)[1]


def test_reuse_after_restart_without_private_fields(tmp_path, calls):
    assert cache.PROFILES == {PROFILE}
    with TestClient(server.create_app(tmp_path)) as client:
        path = submit(client, "first")
        expected = client.get(path + "/result").json()
        assert calls == ALL
        calls.clear()
        assert client.patch(path, json=dict(side="near")).is_success
        assert client.put(path + "/edits", json={"edits": [{"id": "h", "kind": "deleted"}]}).is_success
        cookie = client.cookies.get(server.COOKIE)
    with TestClient(server.create_app(tmp_path), cookies={server.COOKIE: cookie}) as client:
        duplicate = submit(client, "renamed")
        assert duplicate != path and not calls
        assert client.get(duplicate + "/result").json() == expected
        assert client.get(path + "/result").json()["edits"]
        assert client.get(duplicate).json()["side"] is None
        for private in (cache.BASE, cache.BALL, cache.POSE):
            assert client.get(duplicate + "/media/" + private).status_code == 404
        for name in ("result.json", cache.BASE, cache.BALL, cache.POSE, *server.MEDIA):
            assert (folder(tmp_path, duplicate) / name).read_bytes() == (folder(tmp_path, path) / name).read_bytes()
        submit(client, "different", body=b"new bytes")
        assert calls == ALL
        calls.clear()
        client.cookies.clear()
        submit(client, "other-owner")
        assert calls == ALL


def test_recalibration_and_partial_invalidation(tmp_path, calls, monkeypatch):
    with TestClient(server.create_app(tmp_path)) as client:
        path = submit(client, "auto")
        calls.clear()
        assert client.patch(path + "/calibrate", json={"corners": CORNERS}).is_success
        wait_for(client, path)
        assert calls == ["prepare", "events"]
        assert client.get(path + "/result").json()["corners"] == CORNERS
        calls.clear()
        auto = submit(client, "fresh-auto")
        assert client.get(auto + "/result").json()["calibration"] == "estimated"
        assert calls == ["prepare", "events"]
        for key, expected in [
            ("pose.npz", ["pose"]),
            ("tracknet.npz", ["prepare", "track", "events"]),
            ("yolov8n.onnx", ["prepare", "events"]),
            ("ffmpeg", ALL),
        ]:
            calls.clear()
            (tmp_path / key).write_bytes(b"new")
            submit(client, key.replace(".", "-"))
            assert calls == expected
        calls.clear()
        monkeypatch.setenv("RALLY_ANALYSIS_CACHE", "0")
        submit(client, "off")
        assert calls == ALL


def test_rule_change_uses_immutable_detector_input(tmp_path, calls, monkeypatch):
    from . import mix_upload

    with TestClient(server.create_app(tmp_path)) as client:
        path = submit(client, "before")
        original = client.get(path + "/result").json()
        assert "_tracks" in json.loads((folder(tmp_path, path) / cache.BASE).read_bytes())
        cookie = client.cookies.get(server.COOKIE)
        calls.clear()

    # Simulate a restart with a new report rule, keeping the detector stack unchanged.
    digest, refine = adapter._digest, mix_upload.refine

    def updated(report, base, pose):
        assert len(base["_tracks"]) == len(pose["frames"])
        return dict(refine(report, base, pose), updated=True)

    monkeypatch.setattr(adapter, "_digest",
                        lambda path: "changed" if path == Path(mix_upload.__file__) else digest(path))
    monkeypatch.setattr(mix_upload, "refine", updated)
    with TestClient(server.create_app(tmp_path), cookies={server.COOKIE: cookie}) as client:
        new = submit(client, "after")
        assert client.get(new + "/result").json() == dict(original, updated=True)
        assert client.get(path + "/result").json() == original
        assert not calls


@pytest.mark.parametrize("file", ["racket_open/provider.py", "mix_profile.py"])
def test_report_code_change_only_invalidates_report(tmp_path, calls, monkeypatch, file):
    digest = adapter._digest
    before = cache._versions(PROFILE, None)
    monkeypatch.setattr(adapter, "_digest",
                        lambda path: "changed" if path == cache.BENCH / file else digest(path))
    after = cache._versions(PROFILE, None)
    assert {stage for stage, key in after.items() if key != before[stage]} == {"report"}


def test_bad_index_cannot_redirect_to_another_recording(tmp_path, calls):
    with TestClient(server.create_app(tmp_path)) as client:
        submit(client, "first")
        with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
            db.execute("UPDATE analysis_cache SET source=?", (adapter._digest(tmp_path / "probe.py"),))
        db.close()
        calls.clear()
        path = submit(client, "second", body=b"probe.py")
        assert calls == ALL
        assert (folder(tmp_path, path) / cache.VIDEO).read_bytes() == b"playback-probe.py"


@pytest.mark.parametrize("change", ["model", "setting"])
def test_change_during_inference_does_not_publish_cache(tmp_path, calls, monkeypatch, change):
    script = adapter._script

    def mutate(phase, *args):
        if phase == "events":
            if change == "model":
                (tmp_path / "tracknet.npz").write_bytes(b"changed in flight")
            else:
                monkeypatch.setenv("RALLY_FAST_TRACK", "changed in flight")
        return script(phase, *args)

    monkeypatch.setattr(adapter, "_script", mutate)
    with TestClient(server.create_app(tmp_path)) as client:
        submit(client, "first")
        with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
            assert db.execute("SELECT count(*) FROM analysis_cache").fetchone()[0] == 0
        db.close()


def test_manual_repairs_corrupt_images_from_detector_or_verified_peer(tmp_path, calls, monkeypatch):
    script = adapter._script

    def regenerate(phase, work, *args):
        ok = script(phase, work, *args)
        if phase == "events":
            for name in cache.IMAGES:
                (work / name).write_bytes(b"fresh-" + name.encode())
        return ok

    with TestClient(server.create_app(tmp_path)) as client:
        first = submit(client, "first")
        second = submit(client, "second")
        monkeypatch.setattr(adapter, "_script", regenerate)
        for path, expected in ((first, ["prepare", "events"]), (second, [])):
            job = folder(tmp_path, path)
            for name in ("cover.jpg", "near.jpg"):
                (job / name).write_bytes(b"corrupt")
            calls.clear()
            assert client.patch(path + "/calibrate", json={"corners": CORNERS}).is_success
            assert not wait_for(client, path)["error"]
            assert calls == expected
            assert (job / "cover.jpg").read_bytes() == b"fresh-cover.jpg"
            assert (job / "near.jpg").read_bytes() == b"fresh-near.jpg"
            assert (job / "far.jpg").read_bytes() == b"far.jpg"


def test_interrupted_publish_cannot_relabel_recomputed_geometry(tmp_path, calls):
    with TestClient(server.create_app(tmp_path)) as client:
        original = submit(client, "original")
        expected = client.get(original + "/result").json()
        with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
            db.execute("""CREATE TRIGGER reject BEFORE UPDATE OF revision ON jobs
                          BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        assert client.patch(original + "/calibrate", json={"corners": CORNERS}).is_success
        assert wait_for(client, original)["error"]
        assert client.get(original + "/result").json() == expected
        with db:
            db.execute("DROP TRIGGER reject")
        db.close()
        calls.clear()
        fresh = submit(client, "fresh")
        # Original manifest rejects the uncommitted manual intermediate by hash.
        assert calls == ["prepare", "events"]
        assert client.get(fresh + "/result").json() == expected


def test_source_edit_requires_fresh_worker(tmp_path, calls, monkeypatch):
    with TestClient(server.create_app(tmp_path)) as client:
        submit(client, "before")
        calls.clear()
        monkeypatch.setattr(cache, "_local_code", lambda: {})
        submit(client, "after")
        assert calls == ALL
        with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
            assert db.execute("SELECT count(*) FROM analysis_cache").fetchone()[0] == 1
        db.close()


def test_cold_recalibration_does_not_trust_a_previous_track(tmp_path, calls, monkeypatch):
    with TestClient(server.create_app(tmp_path)) as client:
        path = submit(client, "first")
        job = folder(tmp_path, path)
        (job / cache.BALL).write_bytes(b"{}")
        (job / "near.jpg").write_bytes(b"bad")
        monkeypatch.setenv("RALLY_ANALYSIS_CACHE", "0")
        calls.clear()
        assert client.patch(path + "/calibrate", json={"corners": CORNERS}).is_success
        assert not wait_for(client, path)["error"]
        assert calls == ALL
        assert client.get(path + "/result").json()["calibration"] == "manual"
        assert json.loads((job / cache.BALL).read_bytes())["positions"][6] == [230, 165, 3]
        assert (job / "near.jpg").read_bytes() == b"near.jpg"


@pytest.mark.parametrize("damaged,expected", [
    (cache.VIDEO, ALL),
    (cache.BALL, ["prepare", "track", "events"]),
    (cache.BASE, ["prepare", "events"]),
    ("near.jpg", ["prepare", "events"]),
    (cache.POSE, ["pose"]),
    ("result.json", []),
    ("manifest", ALL),
    ("missing-hash", ["pose"]),
])
def test_corrupt_or_incomplete_entry(tmp_path, calls, damaged, expected):
    with TestClient(server.create_app(tmp_path)) as client:
        path = submit(client, "before")
        original = client.get(path + "/result").json()
        calls.clear()
        if damaged in ("manifest", "missing-hash"):
            with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
                value = json.loads(db.execute("SELECT manifest FROM analysis_cache").fetchone()[0])
                del value["files"][cache.POSE]
                db.execute("UPDATE analysis_cache SET manifest=?",
                           ("{" if damaged == "manifest" else json.dumps(value),))
            db.close()
        else:
            (folder(tmp_path, path) / damaged).write_bytes(b"{}")
        new = submit(client, "after")
        assert client.get(new + "/result").json() == original
        assert calls == expected
