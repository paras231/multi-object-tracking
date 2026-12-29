"""Constant-velocity Kalman filter for bounding boxes.

State:       [cx, cy, a, h, vcx, vcy, va, vh]   (a = width / height)
Measurement: [cx, cy, a, h]

Noise scales with box height: large (close) objects move more pixels per frame.
"""

import numpy as np

STD_POSITION = 1.0 / 20
STD_VELOCITY = 1.0 / 160

F = np.eye(8)  # motion model: position += velocity, once per frame
F[:4, 4:] = np.eye(4)
H = np.eye(4, 8)  # we observe the position half of the state


def initiate(measurement):
    """Create (mean, covariance) for a new track, with zero velocity."""
    h = measurement[3]
    mean = np.concatenate([measurement, np.zeros(4)])
    p, v = 2 * STD_POSITION * h, 10 * STD_VELOCITY * h
    std = np.array([p, p, 1e-2, p, v, v, 1e-5, v])
    return mean, np.diag(std**2)


def predict(mean, cov):
    """Advance the state by one frame."""
    p, v = STD_POSITION * mean[3], STD_VELOCITY * mean[3]
    std = np.array([p, p, 1e-2, p, v, v, 1e-5, v])
    return F @ mean, F @ cov @ F.T + np.diag(std**2)


def warp(mean, cov, matrix):
    """Move the state along with the camera. matrix: 2x3 shift/rotation/zoom."""
    rotation, shift = matrix[:, :2], matrix[:, 2]
    zoom = np.sqrt(abs(np.linalg.det(rotation)))
    T = np.eye(8)
    T[:2, :2] = T[4:6, 4:6] = rotation  # center and its velocity
    T[3, 3] = T[7, 7] = zoom  # height and its velocity
    mean = T @ mean
    mean[:2] += shift
    return mean, T @ cov @ T.T


def update(mean, cov, measurement):
    """Correct the state with a matched detection."""
    p = STD_POSITION * mean[3]
    std = np.array([p, p, 1e-1, p])
    S = H @ cov @ H.T + np.diag(std**2)
    K = np.linalg.solve(S, H @ cov).T  # Kalman gain
    return mean + K @ (measurement - H @ mean), cov - K @ S @ K.T
