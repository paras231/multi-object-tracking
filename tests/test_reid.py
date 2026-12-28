import numpy as np

from bytetrack import ByteTracker
from reid import ReIDTracker

FRAME = np.zeros((400, 1000, 3), dtype=np.uint8)
RED, BLUE = np.eye(8)[0], np.eye(8)[1]


class Scene:
    """Feeds a tracker people given as {x: appearance vector}."""

    def __init__(self, **kwargs):
        self.now = {}
        self.tracker = ReIDTracker(ByteTracker(track_buffer=5), self.embed, **kwargs)

    def embed(self, frame, boxes):
        return np.array([self.now[min(self.now, key=lambda x: abs(x - b[0]))] for b in boxes])

    def run(self, people, frames=12, classes=None):
        self.now = people
        boxes = [[x, 100, x + 60, 250] for x in people]
        for _ in range(frames):
            out = self.tracker.update(FRAME, boxes, [0.9] * len(boxes), classes)
        return {round(t.box[0]): i for i, t in out}


def test_returning_person_gets_old_id():
    s = Scene()
    assert s.run({100: RED}) == {100: 1}
    s.run({}, frames=50)
    assert s.run({700: RED}) == {700: 1}
    assert len(s.tracker.matches) == 1


def test_different_person_gets_new_id():
    s = Scene()
    s.run({100: RED})
    s.run({}, frames=50)
    assert s.run({100: BLUE}) == {100: 2}


def test_lookalike_of_visible_person_gets_new_id():
    s = Scene()
    s.run({100: RED})
    assert s.run({100: RED, 700: RED}) == {100: 1, 700: 2}


def test_two_lookalikes_returning_never_share_an_id():
    s = Scene(margin=0)
    s.run({100: RED, 500: BLUE})
    s.run({}, frames=50)
    assert sorted(s.run({200: RED, 700: RED}).values()) == [1, 3]


def test_ambiguous_match_gets_new_id():
    s = Scene()
    s.run({100: RED, 500: RED})
    s.run({}, frames=50)
    assert s.run({300: RED}) == {300: 3}


def test_id_is_pending_until_enough_samples():
    s = Scene()
    assert s.run({100: RED}, frames=1) == {100: None}
    assert s.run({100: RED}, frames=6) == {100: 1}


def test_gallery_forgets_after_max_age():
    s = Scene(max_age=30)
    s.run({100: RED})
    s.run({}, frames=50)
    assert s.run({100: RED}) == {100: 2}


def test_recovered_old_track_does_not_duplicate_id():
    s = Scene()
    s.tracker.tracker.max_lost = 100
    s.run({100: RED})
    s.run({}, frames=3)
    assert s.run({700: RED}) == {700: 1}
    # ByteTrack revives its lost track at x=100 while ID 1 is visible at x=700.
    assert s.run({100: RED, 700: RED}) == {100: 2, 700: 1}


def test_other_classes_skip_reid():
    s = Scene()
    assert s.run({100: RED}, classes=[2]) == {100: 1}
    s.run({}, frames=50)
    assert s.run({100: RED}, classes=[2]) == {100: 2}
