"""Closed-loop decoder variants (T2, T3) and the task-state gain probe (T1) of docs/task_policy_grasp_tests_plan.md.

T2/T3 ``VariantDecoder``: our J1 decoder in control, with
    fingers_from = "ours" | "kite"   (T2 swap: KITE's finger joints with our wrist, or the reverse)
    wrist_from   = "ours" | "kite"
    alpha_fingers, alpha_wrist      (T3: StepGain on our command, probe A's wrapper unchanged)
    calls                           (T3: decoder calls per control step, refine_prediction unchanged)
KITE's decoder is called every step only when a part comes from it. Order: refine (calls) -> step gain -> swap.

T1 ``GainProbe``: KITE's decoder in control (episodes are KITE's own, as in D1). Every ``every``-th step the hand state
given to the decoders is perturbed (fingers opened by a fraction of the way to their open limit; wrist translated by a
fixed offset), and KITE's decoder and ours are each iterated ``iters`` times from it, with the same intent. Logged:
start, every iterate, and KITE's prediction from the unperturbed state (the reference target).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PERTURBATIONS = (("fingers", 0.25), ("fingers", 0.5), ("fingers", 1.0), ("wrist", 0.01), ("wrist", 0.02), ("wrist", 0.05))


class VariantDecoder:
    def __init__(self, original, checkpoint, kite_root, *, fingers_from="ours", wrist_from="ours",
                 alpha_fingers=1.0, alpha_wrist=1.0, calls=1):
        if fingers_from not in ("ours", "kite") or wrist_from not in ("ours", "kite"):
            raise ValueError("fingers_from / wrist_from must be 'ours' or 'kite'")
        if fingers_from == "kite" and wrist_from == "kite":
            raise ValueError("both parts from KITE is KITE's decoder; use decoder=kite")
        self.original, self.checkpoint, self.kite_root = original, checkpoint, kite_root
        self.cfg = dict(fingers_from=fingers_from, wrist_from=wrist_from, alpha_fingers=float(alpha_fingers),
                        alpha_wrist=float(alpha_wrist), calls=int(calls))
        self.adapter = self.gain = None
        self.calls = 0

    def __call__(self, *, runtime, contact_feature, q_prev, seed):
        from getkite.closed_loop.j1_rollout_adapter import StepGain, refine_prediction
        from getkite.policy_rollout import _j1_factory

        c = self.cfg
        if self.adapter is None:
            self.adapter = _j1_factory(runtime, self.checkpoint, self.kite_root)
            if c["alpha_fingers"] != 1.0 or c["alpha_wrist"] != 1.0:
                lo, hi = map(np.asarray, runtime.robot_model.pk_chain.get_joint_limits())
                self.gain = StepGain(c["alpha_wrist"], c["alpha_fingers"], lo[6:], hi[6:])
        qp = np.asarray(q_prev, dtype=np.float32).reshape(1, -1)
        self.n_finger = qp.shape[1] - 6
        q = refine_prediction(self.adapter, c["calls"], runtime=runtime, latent_action=contact_feature,
                              q_prev_shifted=qp, seed=int(seed))
        if self.gain is not None:
            q = self.gain(qp, q)
        q = np.asarray(q, dtype=np.float32).reshape(-1).copy()
        if c["fingers_from"] == "kite" or c["wrist_from"] == "kite":
            qk = np.asarray(self.original(runtime=runtime, contact_feature=contact_feature, q_prev=q_prev, seed=seed),
                            dtype=np.float32).reshape(-1)
            if c["fingers_from"] == "kite":
                q[6:] = qk[6:]
            if c["wrist_from"] == "kite":
                q[:6] = qk[:6]
        self.calls += 1
        return q

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        meta = {"variant": self.cfg, "control_steps": self.calls}
        if self.adapter is not None:
            meta["adapter"] = self.adapter.meta
            if self.gain is not None:
                meta["step_gain"] = self.gain.save(out, self.n_finger)
        (out / "variant.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


import contextlib


@contextlib.contextmanager
def _rng_isolated():
    """Restore torch (CPU and CUDA), numpy and random generator states afterwards."""
    import random

    import torch

    states = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
              np.random.get_state(), random.getstate())
    try:
        yield
    finally:
        torch.set_rng_state(states[0])
        if states[1] is not None:
            torch.cuda.set_rng_state_all(states[1])
        np.random.set_state(states[2])
        random.setstate(states[3])


class GainProbe:
    def __init__(self, original, rows: dict[str, str], kite_root, closing_sign, *, every=10, iters=5, seed=0):
        self.original, self.rows, self.kite_root = original, dict(rows), kite_root
        self.sign = np.asarray(closing_sign, dtype=np.float32)
        self.every, self.iters = int(every), int(iters)
        self.rng = np.random.default_rng(seed)
        self.adapters = None
        self.episode, self.step = -1, 0
        self.log = {k: [] for k in ("episode", "step", "pert", "start", "ref", "q_prev", "iterates")}

    def new_episode(self):
        self.episode += 1
        self.step = 0

    def _starts(self, qp, lo, hi):
        """Perturbed starts from the decoder's input state qp (1-D)."""
        open_limit = np.where(self.sign > 0, lo[6:], hi[6:])  # the limit opposite to the closing direction
        out = []
        for kind, amount in PERTURBATIONS:
            s = qp.copy()
            if kind == "fingers":
                s[6:] = qp[6:] + amount * (open_limit - qp[6:])
            else:
                d = self.rng.normal(size=3)
                s[:3] = qp[:3] + amount * d / np.linalg.norm(d)
            out.append(s)
        return out

    def __call__(self, *, runtime, contact_feature, q_prev, seed):
        q = self.original(runtime=runtime, contact_feature=contact_feature, q_prev=q_prev, seed=seed)
        if self.episode < 0:
            self.new_episode()
        if self.adapters is None:
            from getkite.policy_rollout import _j1_factory

            self.adapters = {n: _j1_factory(runtime, ck, self.kite_root) for n, ck in self.rows.items()}
            lo, hi = runtime.robot_model.pk_chain.get_joint_limits()
            self.lo, self.hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        if self.step % self.every == 0:
            with _rng_isolated():  # KITE's decoder may draw random numbers; the policy must see the same RNG stream
                self._probe(runtime, contact_feature, q_prev, seed, q)
        self.step += 1
        return q

    def _probe(self, runtime, contact_feature, q_prev, seed, q):
        if True:
            qp = np.asarray(q_prev, dtype=np.float32).reshape(-1)
            decs = {"kite": lambda s: np.asarray(self.original(runtime=runtime, contact_feature=contact_feature,
                                                                q_prev=s, seed=seed), np.float32).reshape(-1)}
            for n, a in self.adapters.items():
                decs[n] = (lambda a: lambda s: np.asarray(a.predict(runtime=runtime, latent_action=contact_feature,
                                                                     q_prev_shifted=s.reshape(1, -1), seed=int(seed)),
                                                           np.float32).reshape(-1))(a)
            for p, s0 in enumerate(self._starts(qp, self.lo, self.hi)):
                its = np.zeros((len(decs), self.iters, len(qp)), np.float32)
                for d, f in enumerate(decs.values()):
                    s = s0
                    for k in range(self.iters):
                        s = f(s)
                        its[d, k] = s
                L = self.log
                L["episode"].append(self.episode); L["step"].append(self.step); L["pert"].append(p)
                L["start"].append(s0); L["ref"].append(np.asarray(q, np.float32).reshape(-1)); L["q_prev"].append(qp)
                L["iterates"].append(its)

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.asarray(v) for k, v in self.log.items()}
        np.savez_compressed(out / "gain_probe.npz", decoders=np.asarray(["kite", *self.rows]),
                            perturbations=np.asarray([f"{k}:{a}" for k, a in PERTURBATIONS]),
                            joint_lower=getattr(self, "lo", np.zeros(0)), joint_upper=getattr(self, "hi", np.zeros(0)),
                            closing_sign=self.sign, **arrays)
        (out / "gain_probe.json").write_text(json.dumps({"rows": self.rows, "every": self.every, "iters": self.iters,
                                                         "samples": len(self.log["step"])}, indent=2) + "\n")


def run_variant(*, hand, seed, checkpoint, out, variant: dict, task="placing", count=None, start_index=None,
                device=None, extra=()):
    """Task policy with our decoder in control, modified as ``variant`` (VariantDecoder kwargs)."""
    from getkite.kite_bridge import add_kite_to_path
    from getkite.policy_rollout import run_task_policy

    add_kite_to_path()
    from experiment import pipeline_high_low_policy as pipeline

    original = pipeline.predict_low_level_q_from_contact_latent
    root = add_kite_to_path()
    v = VariantDecoder(original, checkpoint, root, **variant)
    pipeline.predict_low_level_q_from_contact_latent = v
    try:
        # decoder="kite" so run_task_policy does not swap again; our VariantDecoder is already installed.
        m = run_task_policy(task=task, hand=hand, seed=seed, decoder="kite", out=out, count=count,
                            start_index=start_index, device=device, extra=extra)
    finally:
        pipeline.predict_low_level_q_from_contact_latent = original
        v.save(out)
    m["decoder"] = "variant"
    m["variant"] = v.cfg
    m["checkpoint"] = str(Path(checkpoint).resolve())
    (Path(out) / "run_manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    return m


def run_gain_probe(*, hand, seed, rows, out, closing_sign, task="placing", count=None, start_index=None, device=None,
                   extra=()):
    from getkite.decoder_shadow import _count_resets
    from getkite.kite_bridge import add_kite_to_path
    from getkite.policy_rollout import run_task_policy

    root = add_kite_to_path()
    from experiment import pipeline_high_low_policy as pipeline

    original = pipeline.predict_low_level_q_from_contact_latent
    g = GainProbe(original, rows, root, closing_sign)
    pipeline.predict_low_level_q_from_contact_latent = g
    try:
        with _count_resets(g):
            m = run_task_policy(task=task, hand=hand, seed=seed, decoder="kite", out=out, count=count,
                                start_index=start_index, device=device, extra=extra)
    finally:
        pipeline.predict_low_level_q_from_contact_latent = original
        g.save(out)
    return m
