import numpy as np
import pytest

import getkite.policy_rollout as pr
from getkite.decoder_variants import PERTURBATIONS, GainProbe, VariantDecoder

D = 9  # 6 wrist + 3 fingers


class _Adapter:
    meta = {}

    def predict(self, runtime, latent_action, q_prev_shifted, seed):
        return np.asarray(q_prev_shifted, np.float32) + 1.0


class _Chain:
    def get_joint_limits(self):
        return np.full(D, -1.0), np.full(D, 1.0)


class _Runtime:
    robot_model = type("R", (), {"pk_chain": _Chain()})()


def _kite(**k):
    return np.asarray(k["q_prev"], np.float32) * 0 + 5.0


@pytest.fixture(autouse=True)
def fake_adapter(monkeypatch):
    monkeypatch.setattr(pr, "_j1_factory", lambda rt, ck, root: _Adapter())


def call(v, q=0.0):
    return v(runtime=_Runtime(), contact_feature=np.zeros(256), q_prev=np.full(D, q, np.float32), seed=0)


def test_variant_swaps_parts():
    assert np.allclose(call(VariantDecoder(_kite, "x", None)), 1.0)
    q = call(VariantDecoder(_kite, "x", None, fingers_from="kite"))
    assert np.allclose(q[:6], 1.0) and np.allclose(q[6:], 5.0)
    q = call(VariantDecoder(_kite, "x", None, wrist_from="kite"))
    assert np.allclose(q[:6], 5.0) and np.allclose(q[6:], 1.0)
    with pytest.raises(ValueError):
        VariantDecoder(_kite, "x", None, fingers_from="kite", wrist_from="kite")


def test_variant_calls_and_finger_gain():
    assert np.allclose(call(VariantDecoder(_kite, "x", None, calls=3)), 3.0)  # three refinements from 0
    q = call(VariantDecoder(_kite, "x", None, alpha_fingers=2.0), q=-0.5)  # step +1 doubled, clamped to [lo, max(hi, pred)]
    assert np.allclose(q[6:], 1.0) and np.allclose(q[:3], 0.5)


def test_gain_probe_logs_every_perturbation(tmp_path):
    g = GainProbe(_kite, {"a": "x"}, None, closing_sign=np.ones(D - 6), every=2, iters=3)
    g.new_episode()
    for _ in range(4):
        q = call(g, 0.2)
        assert np.allclose(q, 5.0)
    g.save(tmp_path)
    z = np.load(tmp_path / "gain_probe.npz")
    assert len(z["step"]) == 2 * len(PERTURBATIONS)
    assert z["iterates"].shape == (2 * len(PERTURBATIONS), 2, 3, D)
    # fingers fully opened: open limit for closing sign +1 is the lower limit
    assert np.allclose(z["start"][2][6:], -1.0)
    assert np.allclose(z["iterates"][0, 1, 2], z["start"][0] + 3.0)  # ours iterated 3x from the start


def test_gain_probe_does_not_move_global_rng():
    import torch

    def noisy_kite(**k):
        torch.rand(3); np.random.rand(3)  # a decoder that consumes RNG
        return np.asarray(k["q_prev"], np.float32) * 0 + 5.0

    g = GainProbe(noisy_kite, {"a": "x"}, None, closing_sign=np.ones(D - 6), every=1, iters=2)
    torch.manual_seed(0); np.random.seed(0)
    call(g)  # one normal decoder call (consumes once) + the probe (must not consume)
    a = (torch.rand(1).item(), np.random.rand())
    torch.manual_seed(0); np.random.seed(0)
    torch.rand(3); np.random.rand(3)
    assert a == (torch.rand(1).item(), np.random.rand())
