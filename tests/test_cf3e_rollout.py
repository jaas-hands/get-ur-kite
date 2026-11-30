"""Rotation and input guards for the Oracle-Intent adapter; no checkpoints needed."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from getkite.cf3e_rollout import CF3eAdapter, nearby_euler, wrist_matrix
from getkite.cf3e_rollout import refine_prediction


@pytest.mark.parametrize("calls", [1, 2, 3])
def test_refinement_chains_predictions_and_resets_at_next_step(calls):
    class Predictor:
        def __init__(self):
            self.inputs = []

        def predict(self, **kw):
            self.inputs.append(kw)
            return kw["q_prev_shifted"] + 1

    predictor = Predictor()
    intent = np.ones(256)
    for measured in (np.zeros((1, 14)), np.full((1, 14), 10.)):
        result = refine_prediction(predictor, calls, runtime=None,
                                   latent_action=intent, q_prev_shifted=measured, seed=7)
        np.testing.assert_array_equal(result, measured + calls)
        for i, kw in enumerate(predictor.inputs[-calls:]):
            np.testing.assert_array_equal(kw["q_prev_shifted"], measured + i)
            assert kw["latent_action"] is intent and kw["seed"] == 7


def test_refinement_trace_preserves_control_step_rows(tmp_path):
    adapter = CF3eAdapter.__new__(CF3eAdapter)
    adapter.meta = {}
    adapter.rows = [(np.full((1, 14), i), np.full((1, 14), i + 1),
                     np.full((1, 256), i // 3), i * 1e-8) for i in range(6)]
    adapter.save(tmp_path, 3)
    with np.load(tmp_path / "cf3e_actions.npz") as z:
        np.testing.assert_array_equal(z["q_before"][:, 0], [0, 3])
        np.testing.assert_array_equal(z["q_pred"][:, 0], [3, 6])
    with np.load(tmp_path / "cf3e_refinement.npz") as z:
        np.testing.assert_array_equal(z["control_step"], [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(z["call_in_step"], [0, 1, 2, 0, 1, 2])


def test_serial_urdf_rotation_order():
    q = np.array([[0., 0., 0., .4, -.7, 1.2]])
    rx = Rotation.from_rotvec([.4, 0, 0]).as_matrix()
    ry = Rotation.from_rotvec([0, -.7, 0]).as_matrix()
    rz = Rotation.from_rotvec([0, 0, 1.2]).as_matrix()
    np.testing.assert_allclose(wrist_matrix(q)[0], rx @ ry @ rz, atol=1e-12)


def test_angles_across_pi_and_alternative_branch():
    previous = np.array([[-3.15, .2, .8], [.4, 2., -1.], [7., -.3, -7.]])
    target = previous + .001
    R = Rotation.from_euler("XYZ", target).as_matrix()
    result = nearby_euler(R, previous)
    np.testing.assert_allclose(result, target, atol=1e-10)
    np.testing.assert_allclose(Rotation.from_euler("XYZ", result).as_matrix(), R, atol=1e-10)


@pytest.mark.parametrize("q", [np.zeros((1, 13)), np.full((1, 14), np.nan)])
def test_bad_state_fails_before_model_call(q):
    adapter = CF3eAdapter.__new__(CF3eAdapter)
    adapter.nj, adapter.width, adapter.device = 8, 24, torch.device("cpu")
    with pytest.raises(ValueError, match="Invalid robot state"):
        adapter.inputs(q)
