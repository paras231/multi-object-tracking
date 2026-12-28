"""IoU and linear assignment. Boxes are [x1, y1, x2, y2]."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    """Pairwise IoU between boxes a (N, 4) and b (M, 4)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def assign(cost, max_cost):
    """Minimum-cost matching that never pairs anything above max_cost.

    Returns (matches, unmatched_rows, unmatched_cols).
    """
    n, m = cost.shape
    # Clipping makes every forbidden pair equally bad, so the solver will not
    # sacrifice a valid match to make a forbidden one slightly cheaper.
    clipped = np.where(cost <= max_cost, cost, max_cost + 1e-5)
    rows, cols = linear_sum_assignment(clipped)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= max_cost]
    matched_rows = {r for r, _ in matches}
    matched_cols = {c for _, c in matches}
    return (
        matches,
        [i for i in range(n) if i not in matched_rows],
        [j for j in range(m) if j not in matched_cols],
    )
