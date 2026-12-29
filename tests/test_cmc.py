import cv2
import numpy as np

from bytetrack import ByteTracker
from bytetrack import kalman_filter as kf
from bytetrack.cmc import IDENTITY, CameraMotion


def background():
    noise = np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    return cv2.resize(noise, (1280, 720), interpolation=cv2.INTER_CUBIC)


def camera_matrix(dx, dy, angle=0, zoom=1):
    m = cv2.getRotationMatrix2D((640, 360), angle, zoom)
    m[:, 2] += dx, dy
    return m


def moved(image, m):
    return cv2.warpAffine(image, m, (1280, 720), borderMode=cv2.BORDER_REFLECT)


def corner_error(a, b):
    corners = np.array([[0, 0, 1], [1280, 0, 1], [0, 720, 1], [1280, 720, 1]]).T
    return np.linalg.norm(a @ corners - b @ corners, axis=0).max()


def test_estimates_pan_rotation_and_zoom():
    image = background()
    for m in (camera_matrix(40, -15), camera_matrix(10, 5, angle=1.5, zoom=1.03)):
        cam = CameraMotion()
        np.testing.assert_array_equal(cam.estimate(image, []), IDENTITY)
        assert corner_error(cam.estimate(moved(image, m), []), m) < 2


def test_moving_object_does_not_fool_it():
    image = background()
    patch = image[:400, :600].copy()
    a, b = image.copy(), image.copy()
    a[200:600, 200:800] = patch
    b[200:600, 230:830] = patch  # object moves, camera does not
    cam = CameraMotion()
    cam.estimate(a, [[200, 200, 800, 600]])
    assert corner_error(cam.estimate(b, [[230, 200, 830, 600]]), IDENTITY) < 1


def test_blank_frames_fall_back_to_no_motion():
    cam = CameraMotion()
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    cam.estimate(blank, [])
    np.testing.assert_array_equal(cam.estimate(blank, []), IDENTITY)
    assert cam.failures == 1


def test_scoreboard_is_not_mistaken_for_background():
    # Plain grass with a few marks, plus a detailed graphic that never moves.
    grass = np.full((720, 1600, 3), (40, 110, 60), dtype=np.uint8)
    for x, y in np.random.default_rng(1).integers((20, 120), (1580, 700), (25, 2)).tolist():
        cv2.rectangle(grass, (x, y), (x + 14, y + 14), (240, 240, 240), -1)
    cam = CameraMotion()
    for f in range(8):
        frame = grass[:, 12 * f:12 * f + 1280].copy()
        frame[20:70, 60:460] = background()[20:70, 60:460]
        warp = cam.estimate(frame, [])
        if f:
            assert corner_error(warp, np.array([[1.0, 0, -12], [0, 1.0, 0]])) < 2


def test_kalman_warp_moves_and_scales_box():
    mean, cov = kf.initiate(np.array([100.0, 200, 0.5, 80]))
    mean[4:6] = 3, 1
    mean, cov = kf.warp(mean, cov, np.array([[2.0, 0, 10], [0, 2.0, -20]]))
    np.testing.assert_allclose(mean, [210, 380, 0.5, 160, 6, 2, 0, 0])
    np.testing.assert_allclose(cov, cov.T)


def shaky_ids(use_warp):
    """A still object seen by a camera that jerks 60 px left and right."""
    tracker, ids = ByteTracker(), set()
    previous = 0
    for f in range(20):
        offset = 60 * (f % 2)
        warp = np.array([[1.0, 0, offset - previous], [0, 1.0, 0]])
        previous = offset
        x = 300 + offset
        tracks = tracker.update([[x, 100, x + 40, 180]], [0.9], warp=warp if use_warp else None)
        ids |= {t.track_id for t in tracks}
        matched = len(tracks)
    return ids, matched


def test_warp_keeps_id_under_camera_shake():
    assert shaky_ids(True) == ({1}, 1)
    assert shaky_ids(False) != ({1}, 1)
