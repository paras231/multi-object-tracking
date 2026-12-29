"""Camera motion compensation: how did the background move since the last frame?"""

import cv2
import numpy as np

IDENTITY = np.eye(2, 3)


class CameraMotion:
    """Estimates shift, rotation and zoom from background points.

    Broadcast graphics (scoreboards, logos) stay put while the camera moves and
    would look like a static background, so they are detected and ignored.

    width:      frames are shrunk to this width first, for speed.
    min_points: fewer agreeing points than this counts as a failure.
    max_repeat: after a failure, assume the last motion continues for up to this
                many frames, then assume no motion.
    """

    def __init__(self, width=640, min_points=8, max_repeat=5):
        self.width = width
        self.min_points = min_points
        self.max_repeat = max_repeat
        self.reset()

    def reset(self):
        """Forget the previous frame. Call between videos."""
        self._gray = None
        self._points = None
        self._overlay = None  # votes per pixel for "on-screen graphic"
        self._last = IDENTITY
        self._repeated = 0
        self.failures = 0  # frames where no reliable motion was found

    def estimate(self, frame, boxes):
        """Return the 2x3 matrix mapping previous-frame to current-frame pixels.

        frame: BGR image. boxes: (N, 4) xyxy detections in it; these areas are
        ignored, because objects move independently of the camera.
        """
        scale = min(1.0, self.width / frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        if self._overlay is None:
            self._overlay = np.zeros(gray.shape, dtype=np.uint16)

        warp = IDENTITY
        if self._gray is not None:
            warp = self._match(gray)
            if warp is None:
                self.failures += 1
                self._repeated += 1
                warp = self._last if self._repeated <= self.max_repeat else IDENTITY
            else:
                self._repeated = 0
            self._last = warp
        warp = warp.copy()
        warp[:, 2] /= scale  # back to full-resolution pixels

        mask = np.where(self._overlay >= 3, 0, 255).astype(np.uint8)
        for x1, y1, x2, y2 in (np.asarray(boxes).reshape(-1, 4) * scale).astype(int):
            mask[max(y1, 0):max(y2 + 1, 0), max(x1, 0):max(x2 + 1, 0)] = 0
        self._gray = gray
        self._points = cv2.goodFeaturesToTrack(gray, 600, 0.01, 7, mask=mask)
        return warp

    def _match(self, gray):
        if self._points is None or len(self._points) < self.min_points:
            return None
        flow = dict(winSize=(21, 21), maxLevel=4)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self._gray, gray, self._points, None, **flow)
        # Track the points back again; those that don't return home are unreliable.
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self._gray, new, None, **flow)
        error = np.linalg.norm((back - self._points).reshape(-1, 2), axis=1)
        good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (error < 1)
        old, new = self._points[good].reshape(-1, 2), new[good].reshape(-1, 2)

        still = np.linalg.norm(new - old, axis=1) < 0.3
        if still.any() and self._is_small_area(old[still], gray.shape):
            warp = self._fit(old[~still], new[~still])
            if warp is not None:  # the rest moves as one: the still part is a graphic
                for x, y in old[still].astype(int):
                    self._overlay[max(y - 8, 0):y + 9, max(x - 8, 0):x + 9] += 1
                return warp
        return self._fit(old, new)

    @staticmethod
    def _is_small_area(points, shape):
        """True if the points touch under 10% of a 16 x 9 grid over the image."""
        height, width = shape
        cells = {(int(x * 16 / width), int(y * 9 / height)) for x, y in points}
        return len(cells) < 0.1 * 16 * 9

    def _fit(self, old, new):
        if len(old) < self.min_points:
            return None
        warp, inliers = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC, ransacReprojThreshold=2)
        if warp is None or inliers.sum() < max(self.min_points, 0.5 * len(old)):
            return None
        zoom = np.sqrt(abs(np.linalg.det(warp[:, :2])))
        return warp if 0.7 < zoom < 1.4 else None  # beyond this it's a cut, not a zoom
