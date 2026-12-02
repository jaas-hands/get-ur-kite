"""Decoder-swap plumbing for the task-policy runner; no KITE, policy or checkpoint needed."""
import numpy as np
import pytest

from getkite.policy_rollout import _SwappedDecoder, hydra_overrides


def test_overrides_force_single_process_and_seed(tmp_path):
    module, config, ov = hydra_overrides(task="placing", hand="barrett", seed=2, out=tmp_path, count=1)
    assert module == "experiment.evaluate_archived_placing"
    assert config == "task_policies/object_suite_barrett"
    assert "policy_seed=2" in ov and "policy_eval.parallel.num_workers=1" in ov
    assert "policy_eval.count=1" in ov
    assert any(o.startswith("policy_eval.save_results_npz=") and o.endswith("results.npz") for o in ov)


def test_unknown_hand_rejected(tmp_path):
    with pytest.raises(ValueError):
        hydra_overrides(task="keyboard", hand="wuji", seed=1, out=tmp_path)


def test_swapped_decoder_shapes_and_lazy_init():
    built = []

    class Adapter:
        def predict(self, *, runtime, latent_action, q_prev_shifted, seed):
            assert q_prev_shifted.shape == (1, 14) and latent_action.shape == (256,)
            return q_prev_shifted + 1

    def factory(runtime, checkpoint, root):
        built.append((runtime, checkpoint, root))
        return Adapter()

    swap = _SwappedDecoder(factory, "ck.pt", "/kite")
    for _ in range(3):
        q = swap(runtime="rt", contact_feature=np.zeros(256, np.float32), q_prev=np.zeros(14), seed=5)
    assert q.shape == (14,) and np.all(q == 1)
    assert built == [("rt", "ck.pt", "/kite")] and swap.calls == 3


def test_j1_factory_gives_policy_runtime_no_non_contact_stream(monkeypatch):
    """The task-policy runtime lacks non_contact_enabled, which J1RolloutAdapter reads; the factory sets it to False."""
    import types

    import getkite.closed_loop.j1_rollout_adapter as j1
    from getkite.policy_rollout import DECODERS

    seen = {}

    class Fake:
        def __init__(self, runtime, checkpoint, kite_root):
            seen.update(flag=runtime.non_contact_enabled, ck=checkpoint)

    monkeypatch.setattr(j1, "J1RolloutAdapter", Fake)
    runtime = types.SimpleNamespace()
    DECODERS["j1"](runtime, "ck.pt", "kite")
    assert seen == {"flag": False, "ck": "ck.pt"}
    runtime = types.SimpleNamespace(non_contact_enabled=True)  # an Oracle-Intent runtime keeps its own value
    DECODERS["j1"](runtime, "ck.pt", "kite")
    assert seen["flag"] is True
