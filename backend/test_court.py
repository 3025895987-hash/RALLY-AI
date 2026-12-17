"""The geometry fixtures here do not depend on any stored video or annotation."""
import cv2
import numpy as np

from backend import court


def fixture(offset=0, *, painted=True, blocked=False):
    image = np.full((360, 640, 3), (141, 92, 40), np.uint8)
    # This rectangle is larger and brighter than the actual doubles court.
    cv2.rectangle(image, (14, 17), (620, 332), (255, 255, 255), 2)
    corners = np.float32([[219, 82], [416, 85], [502, 287], [124, 282]]) + [offset, 0]
    if painted:
        world = np.float32([[0, 0], [27, 0], [27, 78], [0, 78]])
        matrix = cv2.getPerspectiveTransform(world, np.float32(corners))
        lines = [((x, 0), (x, 78)) for x in [-4.5, 0, 27, 31.5]]
        lines += [((-4.5, y), (31.5, y)) for y in [0, 78]]
        lines += [((0, y), (27, y)) for y in [18, 60]]
        lines.append(((13.5, 18), (13.5, 60)))
        for p, q in cv2.perspectiveTransform(np.float32(lines), matrix):
            cv2.line(image, tuple(p.round().astype(int)), tuple(q.round().astype(int)),
                     (205, 205, 205), 1, cv2.LINE_AA)
    if blocked:
        cv2.rectangle(image, (90+offset, 229), (155+offset, 311), (39, 43, 10), -1)
    return image, corners


def test_outer_frame_and_doubles_lines_do_not_define_singles():
    image, truth = fixture(blocked=True)
    fit = court.estimate([image]*15, 30)
    assert "frames" not in fit
    np.testing.assert_allclose(fit["corners"], truth, atol=2)


def test_pan_and_short_occlusion():
    scenes = [fixture(t) for t in range(39)]
    images = [im for im, _ in scenes]
    images[12] = np.zeros_like(images[0])
    track = court.estimate(images, 30)["frames"]
    assert len(track) == len(images)
    for t, (_, truth) in enumerate(scenes):
        np.testing.assert_allclose(track[str(t)], truth, atol=2)


def test_no_paint_no_fit():
    image, _ = fixture(painted=False)
    for bad in (image, np.zeros_like(image),
                np.random.default_rng(44).integers(0, 255, image.shape, dtype=np.uint8)):
        assert court.estimate([bad], 30) is None
    assert court.estimate([], 30) is None


def test_projective_geometry_matches_opencv():
    _, truth = fixture()
    matrix = cv2.getPerspectiveTransform(court._UNIT, np.float32(truth))
    expected = cv2.perspectiveTransform(court._LINES, matrix)
    actual = court._project(truth[None], court._LINES)
    np.testing.assert_allclose(actual.reshape(expected.shape), expected, atol=1e-4)
