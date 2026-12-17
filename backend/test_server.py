"""Exercise the HTTP contract against private temporary data, without a GPU."""

import json
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from . import highlight, server
from .server import create_app


def analyze(folder, progress, corners=None):
    progress(12, "转码")
    media = (folder / "input.bin").read_bytes()
    (folder / "video.mp4").write_bytes(media)
    for name in ("cover", "near", "far"):
        (folder / f"{name}.jpg").write_bytes(b"poster")
    return {"duration": 3.57, "fps": 30, "events": [], "positions": [], "corners": corners}


def upload(client, key="abc", filename="测试录像.mp4", body=b"0123456789"):
    return client.post("/api/jobs", files={"file": (filename, body, "video/mp4")},
                       data={"requestId": key})


def wait_for(client, path, expected="ready"):
    end = time.monotonic() + 4
    while time.monotonic() < end:
        result = client.get(path).json()
        if result["status"] == expected:
            return result
        time.sleep(0.02)
    pytest.fail(f"expected {expected}: {result}")


def test_upload_replay_and_isolation(tmp_path):
    app = create_app(tmp_path, analyze)
    with TestClient(app) as client:
        assert client.get("/api/jobs").json() == []
        assert client.cookies
        j = upload(client).json()
        assert j["title"] == "测试录像"
        path = "/api/jobs/" + j["id"]
        ready = wait_for(client, path)
        assert ready["progress"] == 100 and ready["duration"] == 3.57
        assert upload(client).json()["id"] == j["id"]
        assert len(client.get("/api/jobs").json()) == 1
        assert client.get(path + "/result").json()["fps"] == 30
        mp4 = path + "/media/video.mp4"
        partial = client.get(mp4, headers={"Range": "bytes=1-3"})
        assert partial.status_code == 206 and partial.content == b"123"
        assert client.head(mp4).headers["content-length"] == "10"
        assert client.get(path + "/media/input.bin").status_code == 404
        assert client.get(path + "/media/near.jpg").content == b"poster"
        assert client.patch(path, json={"side": "near"}).json()["side"] == "near"
        assert client.patch(path, json={"title": "   "}).status_code == 422
        assert client.patch(path, json={"title": "训练 #1"}).json()["title"] == "训练 #1"
        assert client.patch(path, json={"side": "bad"}).status_code == 422
        assert client.post(path + "/retry").status_code == 409
        key = client.cookies.get(server.COOKIE)
        client.cookies.clear()
        assert client.get("/api/jobs").json() == []
        for endpoint in (path, path + "/result", mp4):
            assert client.get(endpoint).status_code == 404
        assert client.patch(path, json={"side": "far"}).status_code == 404
        assert client.post(path + "/retry").status_code == 404
        assert upload(client).json()["id"] != j["id"]
    with TestClient(create_app(tmp_path, analyze), cookies={server.COOKIE: key}) as client:
        assert client.get("/api/jobs").json()[0]["title"] == "训练 #1"
        assert client.get(path).json()["side"] == "near"


def test_validation_and_spa(tmp_path):
    web = tmp_path / "site"
    web.mkdir()
    (web / "index.html").write_text("test", encoding="utf-8")
    with TestClient(create_app(tmp_path / "data", analyze, dist=web)) as client:
        assert client.get("/").text == "test"
        assert client.cookies.get(server.COOKIE)
        assert client.get("/api/health").json()["ok"]
        assert "untrusted" not in client.get("/api/connect", headers={"Host": "untrusted"}).text
        assert client.post("/api/jobs", headers={"Origin": "http://other.test"}).status_code == 403
        assert upload(client, body=b"").status_code == 422
        assert upload(client, key="x" * 130).status_code == 422
        assert upload(client, filename="bad.txt").status_code == 415
        assert client.post("/api/jobs").status_code in (415, 422)
        assert client.get("/api/jobs").json() == []


def test_failed_retry_calibrate(tmp_path):
    failed = False

    def flaky(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise ValueError("未识别到网球")
        return analyze(*args, **kwargs)

    with TestClient(create_app(tmp_path, flaky)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        assert wait_for(client, path, "failed")["error"] == "未识别到网球"
        assert client.get(path + "/result").status_code == 409
        assert client.post(path + "/retry").json()["status"] == "queued"
        revision = wait_for(client, path)["revision"]
        client.patch(path, json={"side": "far"})
        corners = [[230,100], [410,100], [490,280], [149,280]]
        for bad in ([[1,1]] * 4, [1], [[-1,100]] + corners[1:], corners[::-1]):
            assert client.post(path + "/calibrate", json={"corners": bad}).status_code == 422
        res = client.post(path + "/calibrate", json={"corners": corners})
        assert res.json()["status"] == "queued"
        j = wait_for(client, path)
        assert j["revision"] == revision + 1 and j["side"] == "far"
        assert client.get(path + "/result").json()["corners"] == corners


def test_failed_analysis_adjust_cover_and_atomic_recalibration(tmp_path):
    valid = [[230,100], [410,100], [490,280], [149,280]]
    inaccurate = [[220,100], [410,100], [490,280], [149,280]]
    seen = []

    def calibratable(folder, progress, corners):
        seen.append(corners)
        (folder / "cover.jpg").write_bytes(b"preview")
        if corners != valid:
            raise ValueError("未识别到击球")
        result = analyze(folder, progress, corners)
        return {**result, "events": [{"id": "e1", "kind": "hit"}]}

    with TestClient(create_app(tmp_path, calibratable)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        assert wait_for(client, path, "failed")["canCalibrate"] is True
        assert client.get("/api/jobs").json()[0]["canCalibrate"] is True
        cover = path + "/media/cover.jpg"
        assert client.get(cover).content == b"preview"
        for private in ("near.jpg", "video.mp4", "thumb.jpg"):
            assert client.get(path + "/media/" + private).status_code == 409
        other = TestClient(client.app)
        assert other.get(cover).status_code == 404
        assert other.post(path + "/calibrate", json={"corners": valid}).status_code == 404
        other.close()
        assert client.patch(path + "/calibrate", json={"corners": valid}).status_code == 200
        revision = wait_for(client, path)["revision"]
        patch = {"edits": [{"id":"e1", "kind":"deleted"}], "expectedRevision": revision}
        updated = client.put(path + "/edits", json=patch).json()
        assert updated["revision"] == revision + 1
        assert client.put(path + "/edits", json={"edits": [], "expectedRevision": revision}).status_code == 409
        old = client.get(path + "/result").json()
        assert old["edits"] == patch["edits"] and old["corners"] == valid
        for _ in range(2):
            assert client.post(path + "/calibrate", json={"corners": inaccurate}).json()["status"] == "queued"
            failed = wait_for(client, path)
            assert failed["error"] and failed["progress"] == 100
            assert failed["revision"] == updated["revision"]
            assert client.get(path + "/result").json() == old
        assert client.post(path + "/calibrate", json={"corners": valid}).json()["status"] == "ready"
        assert seen == [None, valid, inaccurate, inaccurate]


def test_failed_without_cover_cannot_calibrate(tmp_path):
    def broken(*args):
        raise ValueError("录像损坏")

    with TestClient(create_app(tmp_path, broken)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        assert wait_for(client, path, "failed")["canCalibrate"] is False
        assert client.get(path + "/media/cover.jpg").status_code != 200
        valid = [[230,100], [410,100], [490,280], [149,280]]
        assert client.post(path + "/calibrate", json={"corners": valid}).status_code == 409


def test_shutdown_resume_unfinished(tmp_path):
    started = threading.Event()

    def interruptible(folder, progress, corners):
        started.set()
        if progress.stopping.wait(timeout=2):
            raise InterruptedError
        raise AssertionError("worker did not receive stop signal")

    with TestClient(create_app(tmp_path, interruptible)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        key = client.cookies.get(server.COOKIE)
        assert started.wait(timeout=2)
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
        assert db.execute("SELECT status FROM jobs").fetchone()[0] == "queued"
    db.close()
    with TestClient(create_app(tmp_path, analyze), cookies={server.COOKIE: key}) as client:
        assert wait_for(client, path)["revision"] == 1


def test_old_report_and_correction_survive_publish_failure(tmp_path):
    with TestClient(create_app(tmp_path, analyze)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        wait_for(client, path)
        key = client.cookies.get(server.COOKIE)
        first = client.get(path + "/result").json()
    # Only this test's disposable database is downgraded to the original schema.
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
        db.execute("ALTER TABLE jobs DROP COLUMN pendingCorners")
        db.execute("ALTER TABLE jobs DROP COLUMN resultSlot")
        db.execute("""CREATE TRIGGER fail_publish BEFORE UPDATE OF revision ON jobs
                      BEGIN SELECT RAISE(ABORT, 'simulated interrupted write'); END""")
    db.close()
    corners = [[230,100], [410,100], [490,280], [149,280]]
    with TestClient(create_app(tmp_path, analyze), cookies={server.COOKIE: key}) as client:
        assert client.get(path + "/result").json() == first
        assert client.post(path + "/calibrate", json={"corners": corners}).status_code == 200
        reverted = wait_for(client, path)
        assert reverted["error"] and reverted["revision"] == 1
        assert client.get(path + "/result").json() == first


def test_serial_queue_and_duplicate_requests(tmp_path):
    gate = threading.Event()
    calls = []

    def blocked(folder, progress, corners=None):
        calls.append(folder.name)
        progress(39, "追踪网球")
        gate.wait(3)
        return analyze(folder, progress, corners)

    with TestClient(create_app(tmp_path, blocked)) as client:
        client.get("/api/jobs")
        with ThreadPoolExecutor(max_workers=3) as pool:
            replies = list(pool.map(lambda _: upload(client, key="one").json(), range(3)))
        assert len({r["id"] for r in replies}) == 1
        path = "/api/jobs/" + replies[0]["id"]
        wait_for(client, path, "running")
        second = "/api/jobs/" + upload(client, key="two", body=b"second").json()["id"]
        assert client.get(second).json()["status"] == "queued"
        assert client.get(path + "/media/video.mp4").status_code == 409
        assert len(calls) == 1
        gate.set()
        wait_for(client, second)
        assert len(calls) == 2
        assert client.get(second + "/media/video.mp4").content == b"second"


def test_recover_processing_after_crash(tmp_path):
    with TestClient(create_app(tmp_path, analyze)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        wait_for(client, path)
        key = client.cookies.get(server.COOKIE)
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
        db.execute("UPDATE jobs SET status='running',progress=37")
    db.close()
    with TestClient(create_app(tmp_path, analyze), cookies={server.COOKIE: key}) as client:
        ready = wait_for(client, path)
        assert ready["revision"] == 2 and ready["progress"] == 100


def test_oversize(tmp_path, monkeypatch):
    monkeypatch.setenv("RALLY_MAX_MB", "1")
    with TestClient(create_app(tmp_path, analyze)) as client:
        response = upload(client, body=b"a" * (1024 * 1024 + 1))
        assert response.status_code == 413
        assert isinstance(json.loads(response.text)["detail"], str)
        assert client.get("/api/jobs").json() == []


def test_undo_does_not_overwrite_detector_events(tmp_path):
    events = [{"id": "a", "frame": 186, "time_s": 3.1, "kind": "hit", "side": "near"},
              {"id": "b", "frame": 213, "time_s": 3.55, "kind": "hit", "side": "near"}]

    def sample(*args):
        return {**analyze(*args), "events": events, "providerExtension": "source"}

    with TestClient(create_app(tmp_path, sample)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        revision = wait_for(client, path)["revision"]
        url = path + "/edits"
        correction = {"id": "a", "kind": "bounce", "court_uv": [0.2, 0.9]}
        edits = {"edits": [correction]}
        assert client.put(url, json=edits).json()["revision"] == revision + 1
        assert client.put(url, json=edits).json()["revision"] == revision + 1
        assert client.put(url, json={"edits": [correction, correction]}).status_code == 422
        assert client.put(url, json={"edits": [{"id":"invalid", "kind":"deleted"}]}).status_code == 422
        assert client.patch(path, json={"title": "一段训练", "side": "far"}).json()["side"] == "far"
        report = client.get(path + "/result").json()
        assert report["edits"] == [correction]
        assert report["events"] == events and report["providerExtension"] == "source"
        assert client.put(url, json={"edits": []}).json()["revision"] == revision + 2
        assert client.get(path + "/result").json()["edits"] == []
        assert client.get(path + "/result").json()["events"] == events
        client.cookies.clear()
        assert client.put(url, json=edits).status_code == 404


def test_private_media_and_optional_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "BASE", tmp_path)
    with TestClient(create_app(tmp_path / "data", analyze)) as client:
        assert client.get("/api/coaches").json() == []
        assert client.get("/samples/sample.mp4").status_code == 404
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "sample.mp4").write_bytes(b"012345")
    person = {"name":"测试", "venue":"测试", "tags":["test"], "bio":"测试资料"}
    catalog = tmp_path / "local-coaches.json"
    catalog.write_text(json.dumps([{**person, "private": "excluded"}]), encoding="utf-8-sig")
    with TestClient(create_app(tmp_path / "data", analyze)) as client:
        assert client.get("/api/coaches").json() == [person]
        assert client.get("/samples/sample.mp4", headers={"Range": "bytes=1-3"}).status_code == 404
        assert client.get("/samples/local-coaches.json").status_code == 404
        catalog.write_text("broken source", encoding="utf-8")
        assert client.get("/api/coaches").status_code == 503


def test_highlight_playback_and_privacy(tmp_path):
    # A short red then blue input lets a decoded pixel prove clip ordering.
    fixture = tmp_path / "source.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=red:s=128x72:r=30:d=1",
        "-f", "lavfi", "-i", "color=blue:s=128x72:r=30:d=1",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=2",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a:0",
        "-c:v", "libx264", "-c:a", "aac", str(fixture),
    ], check=True, timeout=10)
    with TestClient(create_app(tmp_path / "data", analyze)) as client:
        job_id = upload(client, body=fixture.read_bytes()).json()["id"]
        path = "/api/jobs/" + job_id
        wait_for(client, path)
        url = path + "/highlight"
        selected = {"ranges": [[1.3, 1.8], [0, 0.3], [0.1, 0.5]]}
        output = client.post(url, json=selected)
        assert output.status_code == 200 and output.headers["content-type"] == "video/mp4"
        assert "attachment" in output.headers["content-disposition"]
        assert output.content.index(b"moov") < output.content.index(b"mdat")
        assert not list((tmp_path / "data").glob("highlight-*"))
        video = tmp_path / "output.mp4"
        video.write_bytes(output.content)
        meta = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_name:format=duration",
            "-of", "json", str(video),
        ], timeout=10))
        assert [s["codec_name"] for s in meta["streams"]] == ["h264", "aac"]
        assert abs(float(meta["format"]["duration"]) - 1) < 0.1
        pixels = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(video), "-vf", "fps=2,scale=1:1", "-pix_fmt",
            "rgb24", "-f", "rawvideo", "pipe:1",
        ], timeout=10)
        assert pixels[0] > 200 and pixels[2] < 20 and pixels[3] < 20 and pixels[5] > 200
        for bad in ([], [[0, 1]] * 13, [[0, 0.02]], [[-1, 1]], [[True, 2]], [["1", 2]], [[1, 0]], [[0, 3]]):
            assert client.post(url, json={"ranges": bad}).status_code == 422
        assert client.post(url, json={**selected, "path": str(fixture)}).status_code == 422
        client.cookies.clear()
        assert client.post(url, json=selected).status_code == 404


def test_highlight_limits_and_cleanup(tmp_path, monkeypatch):
    selected = {"ranges": [[0, 0.5], [1.25, 2.0]]}
    with TestClient(create_app(tmp_path, analyze)) as client:
        path = "/api/jobs/" + upload(client).json()["id"]
        wait_for(client, path)
        endpoint = path + "/highlight"
        assert client.post("/api/jobs/sample/highlight", json=selected).status_code == 404
        monkeypatch.setattr(highlight, "_probe", lambda _: (300, False))
        assert client.post(endpoint, json={"ranges": [[0, 60], [100, 161]]}).status_code == 422
        with highlight.SLOT:
            assert client.post(endpoint, json=selected).status_code == 429

        def timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired("ffmpeg", 90)

        monkeypatch.setattr(highlight, "_render", timeout)
        assert client.post(endpoint, json=selected).status_code == 504
        assert not list(tmp_path.glob("highlight-*"))
