"""Shadow decoding: KITE's decoder drives the episode; our decoders see the same inputs at every step and are only logged.

Diagnostic D1 of docs/task_policy_diagnostics_plan.md. At each control step KITE's evaluator calls
``predict_low_level_q_from_contact_latent(runtime=, contact_feature=, q_prev=, seed=)``. ``ShadowDecoder`` wraps that
function: it returns KITE's prediction unchanged (so the episode is exactly KITE's) and also passes the same intent and
the same previous command to each shadow decoder (``J1RolloutAdapter``, as in ``policy_rollout._j1_factory``), recording

    episode, step                  call index (episode = count of env resets so far, in the evaluator's order)
    latent (N, 256)                the intent
    q_prev (N, D), q_kite (N, D)   the previous command and KITE's prediction (dataset-shifted frame, KITE's joint order)
    q_rows (N, R, D)               each shadow decoder's prediction from the same inputs
    rows, joint_lower, joint_upper names and the hand's joint limits

Two sources, both with KITE's decoder in control:
- ``policy``: the task policy's intents (``run_task_policy(decoder="kite")``),
- ``recorded``: the recorded (Oracle) intents of the same test episodes, KITE's ``rollout_gt_contacts`` replay.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPLAY_CONFIG = {"barrett": "object_suite_barrett", "wuji": "object_suite_wuji", "allegro": "object_suite_allegro"}


class ShadowDecoder:
    def __init__(self, original, rows: dict[str, str], kite_root):
        self.original, self.rows, self.kite_root = original, dict(rows), kite_root
        self.adapters = None
        self.episode, self.step = -1, 0
        self.log = {k: [] for k in ("episode", "step", "latent", "q_prev", "q_kite", "q_rows")}
        self.limits = None
        self.meta = {}

    def new_episode(self):
        self.episode += 1
        self.step = 0

    def __call__(self, *, runtime, contact_feature, q_prev, seed):
        q = self.original(runtime=runtime, contact_feature=contact_feature, q_prev=q_prev, seed=seed)
        if self.adapters is None:
            from getkite.policy_rollout import _j1_factory

            self.adapters = {name: _j1_factory(runtime, ckpt, self.kite_root) for name, ckpt in self.rows.items()}
            lo, hi = runtime.robot_model.pk_chain.get_joint_limits()
            self.limits = (np.asarray(lo, np.float32), np.asarray(hi, np.float32))
            self.meta = {name: a.meta for name, a in self.adapters.items()}
        if self.episode < 0:
            self.new_episode()
        qp = np.asarray(q_prev, dtype=np.float32).reshape(1, -1)
        outs = [np.asarray(a.predict(runtime=runtime, latent_action=contact_feature, q_prev_shifted=qp, seed=int(seed)),
                           dtype=np.float32).reshape(-1) for a in self.adapters.values()]
        L = self.log
        L["episode"].append(self.episode)
        L["step"].append(self.step)
        L["latent"].append(np.asarray(contact_feature, dtype=np.float32).reshape(-1))
        L["q_prev"].append(qp.reshape(-1))
        L["q_kite"].append(np.asarray(q, dtype=np.float32).reshape(-1))
        L["q_rows"].append(np.stack(outs))
        self.step += 1
        return q

    def save(self, out: Path):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.asarray(v) for k, v in self.log.items()}
        if self.limits is not None:
            arrays["joint_lower"], arrays["joint_upper"] = self.limits
        np.savez_compressed(out / "shadow.npz", rows=np.asarray(list(self.rows)), **arrays)
        (out / "shadow_meta.json").write_text(json.dumps(
            {"rows": self.rows, "calls": len(self.log["step"]), "episodes": self.episode + 1, "adapters": self.meta},
            indent=2, default=str) + "\n")


@contextlib.contextmanager
def _count_resets(shadow: ShadowDecoder):
    from experiment.tabletop_sim.env import TabletopManipulationEnv

    orig = TabletopManipulationEnv.reset

    def reset(env, *args, **kwargs):
        shadow.new_episode()
        return orig(env, *args, **kwargs)

    TabletopManipulationEnv.reset = reset
    try:
        yield
    finally:
        TabletopManipulationEnv.reset = orig


def run_policy_shadow(*, hand, seed, rows, out, task="placing", count=None, start_index=None, indices=None,
                      device=None, extra=()):
    """The task policy with KITE's decoder in control, our decoders shadowed. Returns the run manifest."""
    from getkite.kite_bridge import add_kite_to_path
    from getkite.policy_rollout import run_task_policy

    root = add_kite_to_path()
    from experiment import pipeline_high_low_policy as pipeline

    original = pipeline.predict_low_level_q_from_contact_latent
    shadow = ShadowDecoder(original, rows, root)
    pipeline.predict_low_level_q_from_contact_latent = shadow
    try:
        with _count_resets(shadow):
            m = run_task_policy(task=task, hand=hand, seed=seed, decoder="kite", out=out, count=count,
                                start_index=start_index, indices=indices, device=device, extra=extra)
    finally:
        pipeline.predict_low_level_q_from_contact_latent = original
        shadow.save(out)
    return m


def run_recorded_shadow(*, hand, rows, out, count=None, start_index=None, indices=None, device=None, extra=()):
    """KITE's recorded-intent replay (rollout_gt_contacts, shipped test episodes) with KITE's decoder in control, our
    decoders shadowed. Returns a manifest like run_task_policy's."""
    from getkite.kite_bridge import add_kite_to_path
    from getkite.policy_rollout import _git_head, summarize

    root = add_kite_to_path()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import hydra
    from experiment import rollout_gt_contacts as rollout

    if indices is None and (count is not None or start_index is not None):
        s = int(start_index or 0)
        indices = list(range(s, s + int(count if count is not None else 100 - s)))
    config_name = f"rollout_gt_contacts/{REPLAY_CONFIG[hand]}"
    ov = ["online_rollout.parallel.num_workers=1", "online_rollout.render=false", "perception.include_camera_obs=false",
          f"online_rollout.save_results_npz={out / 'results.npz'}"]
    if indices is not None:
        ov.append("online_rollout.indices=[" + ",".join(str(int(i)) for i in indices) + "]")
    if device is not None:
        ov.append(f"online_rollout.device={device}")
    ov.extend(extra)
    manifest = {"source": "recorded", "hand": hand, "config_name": config_name, "overrides": ov, "rows": rows,
                "kite_root": str(root), "getkite_commit": _git_head(Path(__file__).resolve().parents[2]),
                "kite_commit": _git_head(root)}
    original = rollout.predict_low_level_q_from_contact_latent
    shadow = ShadowDecoder(original, rows, root)
    rollout.predict_low_level_q_from_contact_latent = shadow
    old_cwd, old_argv = Path.cwd(), sys.argv
    t0, status = time.time(), "failed"
    try:
        with _count_resets(shadow):
            import os

            os.chdir(root)
            sys.argv = [str(root / "experiment/rollout_gt_contacts.py"), *ov, f"hydra.run.dir={out / 'hydra'}"]
            entry = hydra.main(version_base="1.2", config_path=str(root / "experiment/conf"),
                               config_name=config_name)(rollout.main.__wrapped__)
            try:
                entry()
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise
            status = "ok"
    finally:
        import os

        os.chdir(old_cwd)
        sys.argv = old_argv
        rollout.predict_low_level_q_from_contact_latent = original
        shadow.save(out)
        manifest.update(status=status, seconds=round(time.time() - t0, 1), shadow_calls=len(shadow.log["step"]))
        if (out / "results.npz").is_file():
            manifest["summary"] = summarize(out / "results.npz")
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
