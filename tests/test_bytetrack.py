import numpy as np

from bytetrack import ByteTracker
from bytetrack.matching import assign, iou_matrix


def box(x, y=100, w=40, h=80):
    return [x, y, x + w, y + h]


def ids(tracks):
    return [t.track_id for t in tracks]


def test_iou():
    iou = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou, [[1, 1 / 3, 0]])


def test_assign_respects_max_cost():
    matches, rows, cols = assign(np.array([[0.1, 0.9], [0.2, 0.95]]), 0.5)
    assert matches == [(0, 0)] and rows == [1] and cols == [1]


def test_id_is_stable_and_box_follows_object():
    tracker = ByteTracker()
    for f in range(30):
        tracks = tracker.update([box(5 * f)], [0.9])
        assert ids(tracks) == [1]
    np.testing.assert_allclose(tracks[0].box, box(5 * 29), atol=2)


def test_low_score_detections_keep_track_alive():
    tracker = ByteTracker()
    for f in range(20):
        score = 0.2 if 8 <= f < 14 else 0.9
        assert ids(tracker.update([box(5 * f)], [score])) == [1]


def test_low_score_never_starts_a_track():
    tracker = ByteTracker()
    for _ in range(5):
        assert tracker.update([box(0)], [0.4]) == []


def test_lost_track_recovers_id():
    tracker = ByteTracker()
    for f in range(30):
        hidden = 10 <= f < 20
        tracks = tracker.update([] if hidden else [box(5 * f)], [] if hidden else [0.9])
        assert ids(tracks) == ([] if hidden else [1])


def test_track_expires_after_buffer():
    tracker = ByteTracker(track_buffer=5)
    tracker.update([box(0)], [0.9])
    for _ in range(6):
        tracker.update([], [])
    assert tracker.tracks == []
    tracker.update([box(0)], [0.9])
    assert ids(tracker.update([box(0)], [0.9])) == [2]


def test_single_frame_false_positive_gets_no_id():
    tracker = ByteTracker()
    tracker.update([box(0)], [0.9])
    assert ids(tracker.update([box(0), box(500)], [0.9, 0.9])) == [1]
    assert ids(tracker.update([box(0)], [0.9])) == [1]
    assert len(tracker.tracks) == 1


def test_crossing_objects_keep_ids():
    tracker = ByteTracker()
    for f in range(41):
        # Shuffle order: ids must not depend on detection order.
        dets = [box(10 * f, 100), box(400 - 10 * f, 130)]
        order = [0, 1] if f % 2 == 0 else [1, 0]
        tracks = tracker.update([dets[i] for i in order], [0.9, 0.9])
        if f == 0:
            left, right = ids(tracks)
    final = {t.track_id: t.box[0] for t in tracks}
    assert len(final) == 2
    assert final[left] > 390 and final[right] < 10


def test_classes_do_not_mix():
    tracker = ByteTracker()
    tracker.update([box(0)], [0.9], [0])
    assert tracker.update([box(0)], [0.9], [1]) == []


def test_degenerate_boxes_are_ignored():
    tracker = ByteTracker()
    assert tracker.update([[5, 5, 5, 5], [0, 0, np.nan, 9]], [0.9, 0.9]) == []
