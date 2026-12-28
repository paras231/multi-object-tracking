"""ByteTrack plus a ReID gallery, so returning people get their old ID back.

ByteTrack does the frame-to-frame matching. When it starts a new track, that
track stays pending for a few frames while appearance vectors are collected,
and is then either linked to a known person or registered as a new one.
"""

import numpy as np

from bytetrack.matching import iou_matrix

from .gallery import Gallery


class _Link:
    """Connects one ByteTrack track to a person (None while pending)."""

    def __init__(self, frame_id):
        self.start = frame_id
        self.person = None
        self.vectors = []
        self.last_sample = -10**9


class ReIDTracker:
    """
    tracker:       a ByteTracker.
    embedder:      callable (frame, boxes) -> unit vectors.
    threshold:     minimum similarity to reuse an ID. Higher = fewer wrong
                   merges, but more returning people get a new ID.
    margin:        how far the best match must beat the runner-up.
    samples:       vectors to collect before deciding who a new track is.
    max_wait:      decide after this many frames even with fewer samples.
    sample_every:  frames between gallery updates for known people.
    min_score, max_overlap: only crops at least this confident, and overlapping
                   other boxes (IoU) less than this, are embedded.
    reid_classes:  classes the embedder understands; others keep plain
                   ByteTrack behaviour.
    """

    def __init__(self, tracker, embedder, threshold=0.75, margin=0.03, samples=3,
                 max_wait=15, sample_every=10, min_score=0.6, max_overlap=0.3,
                 max_age=None, reid_classes=(0,)):
        self.tracker = tracker
        self.embedder = embedder
        self.threshold = threshold
        self.margin = margin
        self.samples = samples
        self.max_wait = max_wait
        self.sample_every = sample_every
        self.min_score = min_score
        self.max_overlap = max_overlap
        self.reid_classes = reid_classes
        self.gallery = Gallery(max_age=max_age)
        self.links = {}  # ByteTrack id -> _Link
        self.matches = []  # (frame, person id, similarity) for each reused ID

    def update(self, frame, boxes, scores, class_ids=None, warp=None):
        """Process one frame. Returns [(person_id or None while pending, track)]."""
        tracks = self.tracker.update(boxes, scores, class_ids, warp)
        now = self.tracker.frame_id

        alive = {t.track_id for t in self.tracker.tracks}
        self.links = {i: link for i, link in self.links.items() if i in alive}
        for t in tracks:
            self.links.setdefault(t.track_id, _Link(now))
        # Mark everyone visible first, so no pending track can claim them below.
        for t in tracks:
            person = self.links[t.track_id].person
            if person is not None:
                person.last_seen = now

        self._sample(frame, tracks, now)
        for t in tracks:
            link = self.links[t.track_id]
            if link.person is None and self._ready(link, t, now):
                self._identify(link, now)
        self.gallery.expire(now)

        result = []
        for t in tracks:
            person = self.links[t.track_id].person
            result.append((person.id if person else None, t))
        return result

    def _sample(self, frame, tracks, now):
        """Embed clean crops of the tracks that are due for one."""
        if not tracks:
            return
        height, width = frame.shape[:2]
        boxes = np.array([t.box for t in tracks])
        overlap = iou_matrix(boxes, boxes)
        np.fill_diagonal(overlap, 0)
        crops = np.clip(boxes, 0, [width, height, width, height]).astype(int)

        due, due_boxes = [], []
        for t, box, worst in zip(tracks, crops, overlap.max(axis=1)):
            link = self.links[t.track_id]
            wait = 2 if link.person is None else self.sample_every
            big_enough = box[2] - box[0] >= 20 and box[3] - box[1] >= 40
            if (t.class_id in self.reid_classes and big_enough
                    and t.score >= self.min_score and worst <= self.max_overlap
                    and now - link.last_sample >= wait):
                due.append(link)
                due_boxes.append(box)
        if not due:
            return
        for link, vector in zip(due, self.embedder(frame, due_boxes)):
            link.last_sample = now
            store = link.vectors if link.person is None else link.person.vectors
            store.append(vector)

    def _ready(self, link, track, now):
        return (track.class_id not in self.reid_classes
                or len(link.vectors) >= self.samples
                or now - link.start >= self.max_wait)

    def _identify(self, link, now):
        """Link a pending track to a known person, or register a new one."""
        found = None
        if link.vectors:
            found = self.gallery.find(link.vectors, link.start, self.threshold, self.margin)
        if found:
            similarity, person = found
            self.matches.append((now, person.id, similarity))
            # If ByteTrack still holds a lost track for this person, detach it;
            # should it ever reappear, it is identified from scratch.
            self.links = {i: l for i, l in self.links.items() if l.person is not person}
        else:
            person = self.gallery.new_person()
        person.vectors.extend(link.vectors)
        person.last_seen = now
        link.person, link.vectors = person, []
