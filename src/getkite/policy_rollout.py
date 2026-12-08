"""Run the KITE authors' task (interaction) policy with a swappable low-level decoder.

The task policy (iDP3, frozen) sees the object point cloud and its own previous intents and
outputs a 256-D intent latent per step. KITE's archived evaluators decode every latent with
``experiment.pipeline_high_low_policy.predict_low_level_q_from_contact_latent`` (called from
``predict_low_level_q_from_latent_action`` in the dataset-shifted q frame). That one module
global is the only thing we replace; episodes, policy, controller and success rule stay KITE's.

The policy bundle is private (see scripts/install_kite_task_policies.py); nothing here ships it.

    from getkite.policy_rollout import run_task_policy
    run_task_policy(task="placing", hand="barrett", seed=1, decoder="cf3e",
                    checkpoint=".../best.pt", out="outputs/task_policy/...", count=1)

Decoders: ``kite`` (KITE's own per-hand decoder, unchanged) or ``cf3e`` (J1/CF-3e checkpoint via
``getkite.cf3e_rollout.CF3eAdapter``; verified for Barrett only). New decoders: add a factory to
``DECODERS`` that takes (runtime, checkpoint, kite_root) and returns an object with
``predict(runtime=, latent_action=, q_prev_shifted=(1, D), seed=) -> (1, D)`` and ``save(out)``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

TASKS = {
    # task -> (KITE evaluator module, config prefix, hands with a config in the bundle)
    "placing": ("experiment.evaluate_archived_placing", "object_suite", ("barrett", "allegro", "wuji")),
    "keyboard": ("experiment.evaluate_archived_keyboard", "keyboard", ("barrett", "allegro", "robotiq_stick")),
}


def _cf3e_factory(runtime, checkpoint, kite_root):
    from getkite.cf3e_rollout import CF3eAdapter
    return CF3eAdapter(runtime, checkpoint, kite_root)


def _j1_factory(runtime, checkpoint, kite_root):
    """Any J1 checkpoint (CF-3e, B-new + tail, BW-1, ...) on any hand J1RolloutAdapter knows (Barrett, Wuji, Allegro, NH
    hands). The adapter comes unchanged from eval/new-models; it reads runtime.non_contact_enabled, which only the
    Oracle-Intent runtime has. The task-policy runtime has no non-contact stream, so the field is False here."""
    from getkite.closed_loop.j1_rollout_adapter import J1RolloutAdapter

    if not hasattr(runtime, "non_contact_enabled"):
        runtime.non_contact_enabled = False
    return J1RolloutAdapter(runtime, checkpoint, kite_root)


DECODERS: dict[str, Callable | None] = {"kite": None, "cf3e": _cf3e_factory, "j1": _j1_factory}


class _SwappedDecoder:
    """Stands in for predict_low_level_q_from_contact_latent; builds the adapter on first call."""

    def __init__(self, factory, checkpoint, kite_root):
        self.factory, self.checkpoint, self.kite_root = factory, checkpoint, kite_root
        self.adapter = None
        self.calls = 0

    def __call__(self, *, runtime, contact_feature, q_prev, seed):
        if self.adapter is None:
            self.adapter = self.factory(runtime, self.checkpoint, self.kite_root)
        q = np.asarray(q_prev, dtype=np.float32).reshape(1, -1)
        out = self.adapter.predict(runtime=runtime, latent_action=contact_feature,
                                   q_prev_shifted=q, seed=int(seed))
        self.calls += 1
        return np.asarray(out, dtype=np.float32).reshape(-1)


def _nh_task_config(prefix, hand) -> bool:
    """An NH hand (nh_<name>) whose task-policy config scripts/setup_nh_task_policy_root.py wrote into the KITE root."""
    if not str(hand).startswith("nh_"):
        return False
    from getkite.kite_bridge import add_kite_to_path
    return (add_kite_to_path() / "experiment" / "conf" / "task_policies" / f"{prefix}_{hand}.yaml").is_file()


def hydra_overrides(*, task, hand, seed, out, count=None, start_index=None, indices=None,
                    device=None, extra=()):
    module, prefix, hands = TASKS[task]
    if hand not in hands and not _nh_task_config(prefix, hand):
        raise ValueError(f"{task} has configs for {hands} (plus NH hands set up by "
                         f"scripts/setup_nh_task_policy_root.py), not {hand!r}")
    ov = [f"policy_seed={int(seed)}",
          f"policy_eval.save_results_npz={Path(out).resolve() / 'results.npz'}",
          # The decoder swap lives in this process; worker processes would not see it.
          "policy_eval.parallel.num_workers=1",
          "policy_eval.render=false",
          # An episode that raises (e.g. the object's point cloud goes empty because the hand pushed it out of view or
          # covers it) counts as a failure and is listed in error_indices, as in KITE's evaluator with this option;
          # without it one such episode aborts the whole chunk.
          "policy_eval.continue_on_error=true"]
    if count is not None:
        ov.append(f"policy_eval.count={int(count)}")
    if start_index is not None:
        ov.append(f"policy_eval.start_index={int(start_index)}")
    if indices is not None:
        ov.append("policy_eval.indices=[" + ",".join(str(int(i)) for i in indices) + "]")
    if device is not None:
        ov.append(f"policy_eval.device={device}")
    ov.extend(extra)
    return module, f"task_policies/{prefix}_{hand}", list(dict.fromkeys(ov))


def run_task_policy(*, task, hand, seed, decoder="kite", checkpoint=None, out,
                    count=None, start_index=None, indices=None, device=None, extra=()) -> dict:
    """Run KITE's archived evaluator in this process; returns the run manifest."""
    from getkite.kite_bridge import add_kite_to_path

    if decoder not in DECODERS:
        raise ValueError(f"decoder must be one of {sorted(DECODERS)}")
    if DECODERS[decoder] is not None and not checkpoint:
        raise ValueError(f"decoder={decoder} needs --checkpoint")
    if checkpoint and not Path(checkpoint).is_file():
        raise FileNotFoundError(f"{decoder} checkpoint not found: {checkpoint}")
    root = add_kite_to_path()
    if not (root / "experiment" / "evaluate_archived_placing_policy.py").is_file():
        raise FileNotFoundError(f"Task policies not installed in {root}; run scripts/install_kite_task_policies.py")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    module_name, config_name, overrides = hydra_overrides(
        task=task, hand=hand, seed=seed, out=out, count=count, start_index=start_index,
        indices=indices, device=device, extra=extra)

    import importlib

    import hydra
    from experiment import pipeline_high_low_policy as pipeline

    evaluator = importlib.import_module(module_name)
    original = pipeline.predict_low_level_q_from_contact_latent
    swap = None
    if DECODERS[decoder] is not None:
        swap = _SwappedDecoder(DECODERS[decoder], checkpoint, root)
        pipeline.predict_low_level_q_from_contact_latent = swap

    manifest = {
        "task": task, "hand": hand, "policy_seed": int(seed), "decoder": decoder,
        "checkpoint": None if checkpoint is None else str(Path(checkpoint).resolve()),
        "kite_root": str(root), "config_name": config_name, "overrides": overrides,
        "getkite_commit": _git_head(Path(__file__).resolve().parents[2]),
        "kite_commit": _git_head(root),
    }
    old_cwd, old_argv = Path.cwd(), sys.argv
    t0 = time.time()
    status = "failed"
    try:
        os.chdir(root)  # KITE's configs use paths relative to its root
        sys.argv = [str(root / (module_name.replace(".", "/") + ".py")), *overrides,
                    f"hydra.run.dir={out / 'hydra'}"]
        entry = hydra.main(version_base="1.2", config_path=str(root / "experiment" / "conf"),
                           config_name=config_name)(evaluator.main.__wrapped__)
        try:
            entry()
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise
        status = "ok"
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        pipeline.predict_low_level_q_from_contact_latent = original
        manifest.update(status=status, seconds=round(time.time() - t0, 1))
        if swap is not None:
            manifest["decoder_calls"] = swap.calls
            if swap.adapter is not None:
                swap.adapter.save(out)
        results = out / "results.npz"
        if results.is_file():
            manifest["summary"] = summarize(results)
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def summarize(path) -> dict:
    """Success count from the evaluator's results npz (keys vary slightly between tasks)."""
    with np.load(path, allow_pickle=True) as z:
        keys = list(z.keys())
        succ_key = next((k for k in ("success", "task_success", "successes") if k in z), None)
        summary = {"keys": keys}
        if succ_key is not None:
            s = np.asarray(z[succ_key]).astype(bool).reshape(-1)
            summary.update(episodes=int(s.size), successes=int(s.sum()), success_key=succ_key)
        if "error_indices" in z:
            summary["errors"] = int(np.asarray(z["error_indices"]).size)
            if summary["errors"]:
                summary["error_episode_ids"] = np.asarray(z["error_indices"]).reshape(-1).tolist()
                msgs = [str(m) for m in np.asarray(z["error_messages"]).reshape(-1) if str(m)] if "error_messages" in z else []
                summary["error_messages"] = sorted(set(m[:200] for m in msgs))
        for k in ("source_indices", "source_index"):
            if k in z:
                summary["episode_ids"] = np.asarray(z[k]).reshape(-1).tolist()
                break
    return summary


def _git_head(path: Path) -> str | None:
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None
