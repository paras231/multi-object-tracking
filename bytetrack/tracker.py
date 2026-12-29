"""ByteTrack: Multi-Object Tracking by Associating Every Detection Box.

Paper: https://arxiv.org/abs/2110.06864
"""

from enum import Enum

import numpy as np

from . import kalman_filter as kf
from .matching import assign, iou_matrix


class TrackState(Enum):
    UNCONFIRMED = 0  # seen once; needs a match in the next frame
    TRACKED = 1
    LOST = 2  # not matched recently, may still be recovered


class Track:
    """One object. A freshly created Track is an unconfirmed detection."""

    def __init__(self, box, score, class_id, frame_id):
        self.mean, self.cov = kf.initiate(_to_xyah(box))
        self.score = float(score)
        self.class_id = int(class_id)
        self.state = TrackState.UNCONFIRMED
        self.track_id = None  # assigned on confirmation
        self.start_frame = frame_id
        self.last_frame = frame_id

    @property
    def box(self):
        """Current estimate as [x1, y1, x2, y2]."""
        cx, cy, a, h = self.mean[:4]
        w = a * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def predict(self, warp=None):
        if self.state is TrackState.LOST:
            self.mean[7] = 0  # don't let an unseen box keep growing/shrinking
        self.mean, self.cov = kf.predict(self.mean, self.cov)
        if warp is not None:
            self.mean, self.cov = kf.warp(self.mean, self.cov, warp)

    def update(self, box, score, frame_id):
        self.mean, self.cov = kf.update(self.mean, self.cov, _to_xyah(box))
        self.score = float(score)
        self.last_frame = frame_id
        self.state = TrackState.TRACKED

    def __repr__(self):
        return f"Track(id={self.track_id}, {self.state.name}, box={self.box.round(1)})"


class ByteTracker:
    """
    track_thresh:  detections at or above this score are "high".
    low_thresh:    detections below this score are ignored.
    new_thresh:    minimum score to start a track (default track_thresh + 0.1).
    match_thresh:  max cost (1 - IoU * score) in the first association.
    track_buffer:  how long to keep lost tracks, in frames at 30 FPS.
    frame_rate:    video FPS; scales track_buffer.
    """

    def __init__(self, track_thresh=0.5, low_thresh=0.1, new_thresh=None,
                 match_thresh=0.8, track_buffer=30, frame_rate=30):
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.new_thresh = track_thresh + 0.1 if new_thresh is None else new_thresh
        self.match_thresh = match_thresh
        self.max_lost = max(1, round(track_buffer * frame_rate / 30))
        self.reset()

    def reset(self):
        """Forget everything. Call between videos."""
        self.tracks = []
        self.frame_id = 0
        self._next_id = 1

    def update(self, boxes, scores, class_ids=None, warp=None):
        """Process one frame. Call it for every frame, even with no detections.

        boxes: (N, 4) as [x1, y1, x2, y2]; scores: (N,); class_ids: (N,), optional.
        warp: 2x3 camera motion since the last frame, from CameraMotion, optional.
        Returns the tracks matched in this frame.
        """
        self.frame_id += 1
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if class_ids is None:
            class_ids = np.zeros(len(boxes), dtype=int)
        class_ids = np.asarray(class_ids, dtype=int).reshape(-1)
        if not len(boxes) == len(scores) == len(class_ids):
            raise ValueError("boxes, scores and class_ids must have the same length")

        # Zero-size boxes have no aspect ratio and would break the filter.
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        dets = (boxes, scores, class_ids)
        high = np.flatnonzero(valid & (scores >= self.track_thresh))
        low = np.flatnonzero(valid & (scores >= self.low_thresh) & (scores < self.track_thresh))

        for track in self.tracks:
            track.predict(warp)
        confirmed = [t for t in self.tracks if t.state is not TrackState.UNCONFIRMED]
        unconfirmed = [t for t in self.tracks if t.state is TrackState.UNCONFIRMED]

        # 1. Confirmed tracks (including lost ones) vs. high-score detections.
        rest, high = self._associate(confirmed, high, dets, self.match_thresh, fuse=True)

        # 2. Remaining tracks vs. low-score detections. Lost tracks are left out:
        #    their predictions are too stale to trust with weak detections.
        was_tracked = [t for t in rest if t.state is TrackState.TRACKED]
        rest, _ = self._associate(was_tracked, low, dets, 0.5, fuse=False)
        for track in rest:
            track.state = TrackState.LOST

        # 3. Tracks seen only once vs. leftover high-score detections.
        rest, high = self._associate(unconfirmed, high, dets, 0.7, fuse=True)
        dropped = {id(t) for t in rest}  # no second sighting: likely a false positive

        # 4. Whatever high-score detections remain start new tracks.
        born = [Track(boxes[i], scores[i], class_ids[i], self.frame_id)
                for i in high if scores[i] >= self.new_thresh]
        if self.frame_id == 1:  # nothing to confirm against yet
            for track in born:
                self._confirm(track)

        self.tracks = [
            t for t in self.tracks
            if id(t) not in dropped and self.frame_id - t.last_frame <= self.max_lost
        ] + born
        self._remove_duplicates()
        return [t for t in self.tracks if t.state is TrackState.TRACKED]

    def _associate(self, tracks, det_idx, dets, max_cost, fuse):
        """Match and update tracks. Returns (unmatched tracks, unmatched det_idx)."""
        boxes, scores, class_ids = dets
        similarity = iou_matrix([t.box for t in tracks], boxes[det_idx])
        if fuse:  # prefer confident detections when overlaps are similar
            similarity = similarity * scores[det_idx]
        track_classes = np.array([t.class_id for t in tracks], dtype=int)
        cost = 1 - similarity
        cost[track_classes[:, None] != class_ids[det_idx][None]] = np.inf

        matches, free_tracks, free_dets = assign(cost, max_cost)
        for r, c in matches:
            i = det_idx[c]
            tracks[r].update(boxes[i], scores[i], self.frame_id)
            if tracks[r].track_id is None:
                self._confirm(tracks[r])
        return [tracks[r] for r in free_tracks], det_idx[free_dets]

    def _confirm(self, track):
        track.state = TrackState.TRACKED
        track.track_id = self._next_id
        self._next_id += 1

    def _remove_duplicates(self):
        """If a tracked and a lost track nearly coincide, keep the older one."""
        tracked = [t for t in self.tracks if t.state is TrackState.TRACKED]
        lost = [t for t in self.tracks if t.state is TrackState.LOST]
        iou = iou_matrix([t.box for t in tracked], [t.box for t in lost])
        drop = set()
        for r, c in zip(*np.nonzero(iou > 0.85)):
            a, b = tracked[r], lost[c]
            if a.class_id != b.class_id:
                continue
            age_a = a.last_frame - a.start_frame
            age_b = b.last_frame - b.start_frame
            drop.add(id(b) if age_a > age_b else id(a))
        self.tracks = [t for t in self.tracks if id(t) not in drop]


def _to_xyah(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h])
