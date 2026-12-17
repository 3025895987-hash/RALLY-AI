"""Behavioral regressions for occluded bounces and stroke attribution."""

from copy import deepcopy

import pytest

from backend import contact_review


def _scene():
    # A low, rising rebound while the ball continues towards the camera.
    raw = [[150 + 2 * i, 220 + (i - 12) * (11 if i < 12 else 1)] for i in range(26)]
    report = {
        "fps": 25,
        "calibration": "manual",
        "corners": [[60, 40], [580, 40], [580, 300], [60, 300]],
        "positions": deepcopy(raw),
        "events": [],
        "_tracks": [{} for _ in raw],
        "_cuts": [],
    }
    return report, raw


@pytest.mark.parametrize("lost", [1, 3])
def test_rebound_between_measurements(lost):
    r, raw = _scene()
    for k in range(12 - lost, 13 + lost):
        raw[k] = None
        r["positions"][k] = None if lost > 1 else [150 + 2 * k, 196 + 6 * (k - 10)]
    from backend import rebounds

    drops = rebounds.repair(r, raw, None)
    assert len(drops) == 1 and abs(drops[0]["frame"] - 12) <= 1
    assert abs(r["positions"][12][1] - 220) < 3
    assert raw[12] is None


def test_no_rebound_on_straight_path_or_across_a_cut():
    from backend import rebounds

    r, raw = _scene()
    r["_cuts"] = [12]
    raw[11:14] = [None] * 3
    assert not rebounds.repair(r, raw, None)
    assert r["positions"][12] is None
    r, raw = _scene()
    raw = [[100 + i * 4, 110 + i * 3] for i in range(26)]
    raw[9:16] = [None] * 7
    r["positions"] = deepcopy(raw)
    assert not rebounds.repair(r, raw, None)


def test_shot_link_uses_first_opposing_bounce_before_next_hit():
    r, _ = _scene()

    def bounce(i, depth):
        return {"kind": "bounce", "id": f"b{i}", "time_s": i / 25, "frame": i, "court_uv": [0.25, depth]}

    hit = {"kind": "hit", "id": "h", "frame": 0, "side": "near", "time_s": 0}
    events = [hit, bounce(3, 0.87), bounce(18, 0.15), bounce(19, 0.11)]
    contact_review.link_landings(events, r)
    assert [e.get("shot_id") for e in events] == [None, None, "h", None]
    # In a different sequence, the second hit interrupts the first flight.
    events = [hit, dict(hit, id="h2", side="far", frame=14, time_s=0.56), bounce(18, 0.15)]
    contact_review.link_landings(events, r)
    assert not any("shot_id" in e for e in events)


def test_release_on_same_half_is_not_an_extra_bounce():
    from backend import rebounds

    r, _ = _scene()
    r["positions"][11:16] = [[171, 218], [173, 220], [176, 224], [184, 210], [191, 197]]
    hit = {
        "id": "face-11",
        "kind": "hit",
        "side": "near",
        "frame": 11,
        "time_s": 0.44,
        "image_xy": [171, 218],
    }
    release = {"id": "e13", "kind": "bounce", "frame": 13, "time_s": 0.52, "court_uv": [0.2, 0.85]}
    landing = {"id": "e24", "kind": "bounce", "frame": 24, "time_s": 0.96, "court_uv": [0.8, 0.15]}
    events = [hit, release, landing]
    rebounds.merge(r, events, [], 0, 26)
    contact_review.link_landings(events, r)
    assert events == [hit, landing]
    assert hit["frame"] == 13 and hit["image_xy"] == r["positions"][13]
    assert landing["shot_id"] == hit["id"]


def test_repair_does_not_add_contacts_or_join_a_cut(monkeypatch):
    r, raw = _scene()
    for i in range(9, 16):
        r["positions"][i] = raw[i] = None
    r["_cuts"] = [22]
    events = [
        {"id": "h", "kind": "hit", "side": "far", "frame": 2, "time_s": 0.08},
        {"id": "e23", "kind": "bounce", "frame": 23, "time_s": 0.92, "court_uv": [0.3, 0.2]},
    ]

    def contacts(report, pose, cuts):
        assert report["positions"][12] is None
        return events

    monkeypatch.setattr(contact_review.shot_segments, "refine", contacts)
    after = contact_review.finalize(r, {}, raw=raw)
    assert after["positions"][12] == [174, 220]
    assert [e["kind"] for e in after["events"]] == ["hit", "bounce"]
    assert after["events"][1]["shot_id"] == "h"
    assert [part["count"] for part in after["rallies"]] == [1, 0]
    assert not any(k.startswith("_") for k in after)


def test_do_not_double_count_an_existing_landing_in_one_flight():
    from backend import rebounds

    r, _ = _scene()
    first = {"id": "e8", "kind": "bounce", "frame": 8, "court_uv": [0.4, 0.8], "time_s": 0.32}
    events = [
        {"id": "a", "kind": "hit", "side": "far", "frame": 0, "time_s": 0},
        first,
        {"id": "b", "kind": "hit", "side": "near", "frame": 25, "time_s": 1},
    ]
    second = dict(first, id="rebound-17", frame=17, time_s=0.68)
    rebounds.merge(r, events, [second], 0, 26)
    assert len(events) == 3 and first in events
