import numpy as np
import pytest

from getkite.trace_metrics import pose_gap, limit_excess, first_sustained


def test_pose_gap_units_and_rotation_wrap():
    a = np.zeros((1, 8)); b = a.copy()
    a[0, 3] = np.deg2rad(179); b[0, 3] = np.deg2rad(-179)
    b[0, :3] = [.003, .004, 0]; b[0, 6:] = [.1, .02]
    gap = pose_gap(a, b, np.array([2., 1.]))
    np.testing.assert_allclose(gap["wrist_mm"], [5.])
    np.testing.assert_allclose(gap["wrist_deg"], [2.])
    np.testing.assert_allclose(gap["joint_max_pct"], [5.])


def test_equal_poses_have_no_error():
    a = np.array([[1, 2, 3, .2, 1.8, -2, .1]])
    assert all(np.allclose(v, 0) for v in pose_gap(a, a, [2.]).values())


def test_invalid_pose_fails():
    with pytest.raises(ValueError):
        pose_gap(np.zeros((2, 7)), np.zeros((1, 7)), [1.])
    with pytest.raises(ValueError):
        pose_gap(np.zeros((1, 7)), np.zeros((1, 7)), [0.])


def test_limit_excess_including_exact_boundaries():
    q = np.array([[0, 2], [-.1, 2.3], [1, 1]])
    np.testing.assert_allclose(limit_excess(q, [[0, 1], [1, 2]]), [[0, 0], [.1, .3], [0, 0]])


def test_sustained_gap_ignores_isolated_peaks():
    assert first_sustained([6, 0, 7, 8, 9], 5) == 2
    assert first_sustained([5, 5, 5], 5) is None
    assert first_sustained([6, 0, 6], 5) is None
