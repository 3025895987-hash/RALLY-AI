"""Racket alignment and access to the normalized overlay."""
import pytest
from fastapi.testclient import TestClient

from . import ordered, server


def test_overlay_scales_points_without_changing_report():
    racket = dict(points=[[300, 192, .9], [300, 228, .6], [300, 262, .9],
                          [285, 210, .6], [315, 210, .6]])
    pose = dict(width=1920, height=1080, frames=[[], [racket]], fps=30, names=ordered.NAMES)
    source = dict(fps=30, positions=[None, None], events=[])
    report = ordered.with_overlay(source, pose)
    assert report["racket_frames"] == {"1": [[[100, 64], [100, 76], [100, 87.33],
                                             [95, 70], [105, 70]]]}
    assert "racket_frames" not in source
    assert report["events"] == [] and report["positions"] == [None, None]


@pytest.mark.parametrize("change", [dict(fps=60), dict(names=[]), dict(frames=[])])
def test_overlay_rejects_misaligned_detections(change):
    pose = dict(fps=30, names=ordered.NAMES, frames=[[]], width=640, height=360)
    with pytest.raises(ValueError, match="球拍"):
        ordered.with_overlay(dict(fps=30, positions=[None]), {**pose, **change})


def test_connect_uses_configured_lan_address(tmp_path, monkeypatch):
    monkeypatch.setenv("RALLY_BIND", "192.168.1.22")
    monkeypatch.setenv("RALLY_PORT", "8765")
    with TestClient(server.create_app(tmp_path)) as client:
        assert client.get("/api/connect").json()["urls"] == ["http://192.168.1.22:8765"]
