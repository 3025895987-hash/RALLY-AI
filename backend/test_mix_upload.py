"""Exercise the upload queue and event rules independently of model weights."""

import json

from fastapi.testclient import TestClient

from . import contact_review, mix_upload, ordered, server, store
from .test_server import analyze as fake_media, upload, wait_for


def test_upload_uses_default_analyzer_and_recomputes_on_calibration(tmp_path, monkeypatch):
    calls = []

    def detect(folder, progress, corners, *, enriched):
        assert enriched
        calls.append(corners)
        base = fake_media(folder, progress, corners)
        positions = [None] * 30
        positions[10:21] = [[350 - 5 * i, 40 + 20 * i] for i in range(11)]
        (folder / ".ball-cache.json").write_text(json.dumps({"positions": positions}))
        return dict(
            base, duration=1.2, fps=25, positions=positions, calibration="manual" if corners else "auto",
            _tracks=[{"far": [350, 72, 20, 40, .7, 0]} for _ in positions], _cuts=[],
            events=[
                dict(id="drop", kind="bounce", frame=20, time_s=.8, image_xy=[300, 240], court_uv=[.4, .72]),
                dict(id="reply", kind="hit", frame=26, time_s=1.04, image_xy=[260, 260], side="near"),
            ],
        )

    def rackets(video, work, progress, result, detector):
        assert detector == "v1" and video.read_bytes() == b"new upload"
        frames = [[] for _ in result["positions"]]
        frames[10] = [{"points": [[350, 40, .9]] * 5}]
        pose = dict(width=640, height=360, frames=frames, fps=25, names=ordered.NAMES)
        (work / "rackets.json").write_text(json.dumps(pose))
        return pose

    assert store.provider() is mix_upload.analyze
    monkeypatch.setattr(contact_review.adapter, "analyze", detect)
    monkeypatch.setattr(contact_review, "_infer", rackets)
    monkeypatch.setattr(contact_review.shot_segments, "refine", lambda r, pose, cuts: r["events"])
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("upload")
    with TestClient(server.create_app(tmp_path / "data", dist=site)) as client:
        health = client.get("/api/health").json()
        assert health["vision"] == "contact-review-mix"
        assert health["reportVersion"] == 3 and health["courtCalibration"] == "auto-v1"
        assert client.get("/").text == "upload"
        assert client.get("/api/jobs").json() == []
        assert client.get("/samples/result.json").status_code == 404
        assert client.get("/jobs.sqlite3").status_code == 404
        job = upload(client, filename="training.mp4", body=b"new upload")
        path = "/api/jobs/" + job.json()["id"]
        wait_for(client, path)
        report = client.get(path + "/result").json()
        assert report["vision"] == health["vision"]
        assert report["canReviewOutcome"] is True
        assert report["racket_frames"] == {"10": [[[350, 40]] * 5]}
        assert not {"_tracks", "_paths", "_cuts"} & report.keys()
        serve, drop, reply = report["events"]
        assert serve["stroke"] == "serve" and serve["estimated"] and serve["side"] == "far"
        assert drop["shot_id"] == serve["id"] and reply["side"] == "near"
        marks = [{"id":serve["id"], "kind":"hit", "side":"far", "stroke":"serve", "verdict":"net"}]
        assert client.put(path+"/edits", json={"edits":marks, "expectedRevision":1}).is_success
        corrected = client.get(path+"/result").json()
        assert corrected["edits"] == marks and corrected["events"] == report["events"]
        assert client.put(path+"/edits", json={"edits":[dict(id=drop["id"],kind="bounce",verdict="in")]}).status_code == 422
        assert client.put(path+"/edits", json={"edits":[],"expectedRevision":2}).is_success
        assert client.get(path+"/result").json()["edits"] == []
        corners = [[240, 100], [400, 100], [470, 290], [165, 290]]
        assert client.post(path + "/calibrate", json={"corners": corners}).is_success
        assert wait_for(client, path)["revision"] == 4
        updated = client.get(path + "/result").json()
        assert updated["calibration"] == "manual" and updated["vision"] == health["vision"]
        assert calls == [None, corners]


def test_serve_attempt_recovery_does_not_require_a_valid_landing():
    from benchmark.mix_profile import _serve, _near_serves
    tracks = [{"far":[350,72,20,40,.7,0],"near":[310,240,60,100,.6,1]} for _ in range(80)]
    points = [None]*80
    points[10:17] = [[350+j*4,40+j*20] for j in range(7)]
    for landing in ([1.2,.65], [.75,.70], [.3,.96], [.5,.43], None):
        events = [] if landing is None else [dict(id="b",frame=17,kind="bounce",court_uv=landing)]
        _serve(events,points,tracks,0,25)
        assert events[0]["stroke"] == "serve" and events[0]["side"] == "far"
        assert events[0]["frame"]==10
    points[60:67]=points[10:17]
    events=[]
    _serve(events,points,tracks,0,25)
    assert [e["frame"] for e in events]==[10,60]
    pose=dict(width=640,height=360,frames=[[] for _ in tracks])
    pose["frames"][8]=[dict(points=[[310,154],[310,166],[310,184],[304,160],[316,160]])]
    near=[None]*80
    near[6:13]=[[311,147],[310,153],[310,160],[304,153],[298,146],[292,139],[286,132]]
    events=[]
    _near_serves(events,near,tracks,pose,0,len(near),25)
    assert len(events)==1 and events[0]["side"]=="near" and events[0]["stroke"]=="serve"
    _near_serves(events,near,tracks,pose,0,len(near),25)
    assert len(events)==1
    events=[]
    _near_serves(events,near,tracks,pose,0,10,25)
    assert not events


def test_serve_detection_moves_with_observations_and_requires_evidence():
    from benchmark.mix_profile import _serve

    fps, size = 25, 300
    player = {"far": [350, 72, 20, 40, .7, 0]}
    for offset in (10, 17, 40, 121):
        points = [None] * size
        events = []
        _serve(events, points, [player] * size, 0, fps)
        assert not events
        points[offset:offset + 7] = [[350 + j * 4, 40 + j * 20] for j in range(7)]
        _serve(events, points, [{}] * size, 0, fps)
        assert not events
        _serve(events, points, [player] * size, 0, fps)
        assert len(events) == 1
        assert events[0]["frame"] == offset
        assert events[0]["time_s"] == offset / fps
        assert events[0]["estimated"]


def test_opposite_landings_alone_do_not_create_a_return():
    from benchmark.mix_profile import _return

    tracks = [{"far": [320, 80, 20, 34, .5, 0]} for _ in range(32)]
    pose = dict(frames=[[] for _ in tracks], width=640, height=360)
    points = [[320, 75 + 4 * j] for j in range(32)]
    assert _return(0, 31, points, tracks, pose, 25) is None
    assert _return(0, 31, [None] * len(points), tracks, pose, 25) is None
