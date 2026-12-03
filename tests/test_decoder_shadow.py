import numpy as np

import getkite.policy_rollout as pr
from getkite.decoder_shadow import ShadowDecoder


class _Adapter:
    meta = {"fake": True}

    def predict(self, runtime, latent_action, q_prev_shifted, seed):
        return q_prev_shifted + 1


class _Chain:
    def get_joint_limits(self):
        return [np.zeros(3)], [np.ones(3)]


class _Runtime:
    robot_model = type("R", (), {"pk_chain": _Chain()})()


def test_shadow_returns_kite_prediction_and_logs_every_row(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "_j1_factory", lambda rt, ck, root: _Adapter())
    s = ShadowDecoder(lambda **k: k["q_prev"] * 2, {"a": "x", "b": "y"}, None)
    for _ in range(2):
        s.new_episode()
        for t in range(3):
            q = s(runtime=_Runtime(), contact_feature=np.ones(4), q_prev=np.full(3, t, np.float32), seed=0)
            assert np.allclose(q, 2 * t)  # KITE's prediction passes through unchanged
    s.save(tmp_path)
    z = np.load(tmp_path / "shadow.npz")
    assert z["episode"].tolist() == [0, 0, 0, 1, 1, 1]
    assert z["step"].tolist() == [0, 1, 2, 0, 1, 2]
    assert z["q_rows"].shape == (6, 2, 3)
    assert np.allclose(z["q_rows"][2], 3.0) and np.allclose(z["q_kite"][2], 4.0)
    assert z["rows"].tolist() == ["a", "b"]
