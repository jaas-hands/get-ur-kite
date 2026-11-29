"""Pose tracking diagnostics; rotations use geodesic angles, joints use their ranges."""
import numpy as np
from scipy.spatial.transform import Rotation


def pose_gap(a, b, joint_range):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 6 + len(joint_range):
        raise ValueError("Expected equally shaped floating-hand poses")
    joint_range = np.asarray(joint_range)
    if np.any(joint_range <= 0) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite pose or invalid joint range")
    ra, rb = Rotation.from_euler("XYZ", a[:, 3:6]), Rotation.from_euler("XYZ", b[:, 3:6])
    return {
        "wrist_mm": np.linalg.norm(a[:, :3] - b[:, :3], axis=1) * 1000,
        "wrist_deg": np.rad2deg((ra.inv() * rb).magnitude()),
        "joint_max_pct": (np.abs(a[:, 6:] - b[:, 6:]) / joint_range).max(1) * 100,
    }


def limit_excess(q, limits):
    """Per-joint amount beyond each limit, in the joint's native units."""
    q, limits = np.asarray(q), np.asarray(limits)
    return np.maximum(np.maximum(limits[:, 0] - q, q - limits[:, 1]), 0)


def first_sustained(values, threshold, count=3):
    hit = np.asarray(values) > threshold
    for i in range(len(hit) - count + 1):
        if hit[i:i + count].all():
            return i
    return None
