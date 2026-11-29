"""Compare one Barrett Oracle-Intent episode with KITE and CF-3e.

Run demo_task.py --trace for each decoder first; see docs/EPISODE55_ANALYSIS.md.
Exports portable traces, plots and same-state decoder comparisons. Does not train.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from getkite.cf3e_rollout import CF3eAdapter, wrist_matrix
from getkite.kite_bridge import add_kite_to_path
from getkite.trace_metrics import pose_gap, limit_excess, first_sustained

PHASES = {0: "pregrasp", 1: "approach", 2: "close", 3: "lift", 4: "transfer", 5: "release", 6: "approach high"}
COLORS = {"kite": "#1b6ca8", "cf3e": "#cf5538"}


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def normalise(folder, decoder):
    built = load_npz(folder / "rollout_trace.npz")
    sensed = load_npz(folder / "execution_trace.npz")
    assert len(built["source_indices"]) == 1
    assert str(built["proprio_source"]) == "executed"
    assert not any(str(e) for e in built["error_messages"])
    n = int(built["completed_steps"][0])
    np.testing.assert_array_equal(built["low_level_policy_step"], np.arange(n))
    np.testing.assert_array_equal(built["low_level_action_repeat_index"], np.zeros(n))
    np.testing.assert_allclose(sensed["q_before_world"], built["low_level_q_input_world"], atol=1e-7)
    np.testing.assert_allclose(sensed["q_after_world"][:-1], sensed["q_before_world"][1:], atol=1e-7)
    # Verify the sensor values against KITE's independently recorded raw simulator arrays.
    np.testing.assert_allclose(built["executed_ctrl"][:, sensed["actuator_indices"]], sensed["executed_ctrl_native"], atol=1e-6)
    np.testing.assert_allclose(built["executed_qpos"][:, sensed["qpos_indices"][6:]], sensed["q_after_world"][:, 6:], atol=1e-7)
    source = torch.load(str(built["contact_source_pt_path"]), map_location="cpu", weights_only=False)
    ep = int(built["contact_episode_indices"][0])
    ends = source["episode_ends"]
    sl = slice(int(ends[ep - 1]) if ep else 0, int(ends[ep]))
    data = source["data"]
    shift = built["dataset_xyz_translation"]
    target = built["low_level_q_target_world"]
    qbefore, qpred = sensed["q_before_world"].copy(), target.copy()
    qbefore[:, :3] += shift; qpred[:, :3] += shift
    z = data["latent_action"][sl].numpy()
    if decoder == "cf3e":
        original = load_npz(folder / "cf3e_actions.npz")
        np.testing.assert_allclose(qbefore, original["q_before"], atol=1e-6)
        np.testing.assert_allclose(qpred[:, 6:], original["q_pred"][:, 6:], atol=1e-6)
        np.testing.assert_allclose(wrist_matrix(qpred), wrist_matrix(original["q_pred"]), atol=2e-6)
        np.testing.assert_array_equal(z, original["intent"])
    expected_ctrl = np.clip(sensed["requested_native"], sensed["ctrl_limits"][:, 0], sensed["ctrl_limits"][:, 1])
    np.testing.assert_allclose(expected_ctrl, sensed["executed_ctrl_native"], atol=1e-6)
    cloud = data["contact_action"][sl].numpy()
    cloud_world = data["contact_action_world"][sl].numpy()
    valid = data["contact_action_valid_mask"][sl].numpy().astype(bool)
    np.testing.assert_allclose((cloud_world[..., :3] + shift)[valid], cloud[..., :3][valid], atol=1e-6)
    assert len(z) == n == len(sensed["q_before_world"])
    return dict(**sensed, q_before=qbefore, q_pred=qpred, q_target_world=target,
                q_execute_world=built["low_level_q_execute_world"], intent=z,
                requested_contacts_world=cloud_world, contact_valid=valid,
                phase=data["phase"][sl].numpy().reshape(-1),
                object_pose_before=built["object_pose_before"], object_pose_after=built["object_pose_after"],
                source_episode=built["source_indices"][0], dataset_shift=shift), built


@torch.no_grad()
def contact_distance(adapter, q_world, contacts, valid):
    r, qc, R, t = adapter.inputs(q_world)
    bank = adapter.bank
    RR, tt = bank.fk(r, bank.expand(r, qc), R, t)
    idx = torch.arange(int(bank.n_points[0])).expand(len(r), -1)
    points, _ = bank.points(r, RR, tt, idx)
    distances = []
    for p, c, keep in zip(points.cpu().numpy(), contacts, valid):
        if not keep.any():
            raise ValueError("No valid target contact at this step")
        distances.append(cKDTree(p).query(c[keep, :3])[0].mean() * 1000)
    return np.asarray(distances)


def annotate(ax, phase, *, labels=False):
    starts = np.r_[0, np.flatnonzero(phase[1:] != phase[:-1]) + 1]
    for i, start in enumerate(starts):
        stop = starts[i + 1] if i + 1 < len(starts) else len(phase)
        ax.axvspan(start, stop, color="black", alpha=.025 if i % 2 else .065, linewidth=0)
        if start: ax.axvline(start, color="#888", lw=.7, alpha=.5)
        if labels:
            ax.text((start + stop) / 2, 1.025, PHASES[int(phase[start])], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)
    ax.set_xlim(0, len(phase) - 1); ax.grid(alpha=.2)
    ax.set_xlabel("Control step (0-based; 20 Hz)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    a = ap.parse_args(); a.run = a.run.resolve(); a.checkpoint = a.checkpoint.resolve()
    out = a.run / "analysis"; out.mkdir(exist_ok=True)
    root = add_kite_to_path()
    if sys.platform == "darwin":
        os.environ["MUJOCO_GL"] = "glfw"
    from experiment import rollout_gt_contacts as rollout
    traces, built = {}, {}
    for name in ("kite", "cf3e"):
        traces[name], built[name] = normalise(a.run / name, name)
    for key in ("source_indices", "contact_episode_indices", "initial_robot_model_q_world", "dataset_xyz_translation", "dt", "frame_skip"):
        np.testing.assert_array_equal(built["kite"][key], built["cf3e"][key])
    for key in ("intent", "phase", "requested_contacts_world", "contact_valid", "joint_names", "ctrl_limits"):
        np.testing.assert_array_equal(traces["kite"][key], traces["cf3e"][key])
    cfgs = [OmegaConf.to_container(OmegaConf.load(a.run / n / "hydra/.hydra/config.yaml"), resolve=True) for n in ("kite", "cf3e")]
    for cfg in cfgs:
        for key in ("save_results_npz", "save_vis_trace_npz"):
            cfg["online_rollout"].pop(key, None)
    assert cfgs[0] == cfgs[1], "Simulator configurations differ"
    cfg = cfgs[0]
    old = Path.cwd(); os.chdir(root)
    try:
        runtime = rollout._load_online_low_level_runtime(
            low_level_config_path=Path(str(built["kite"]["low_level_config_path"])),
            low_level_checkpoint_path=Path(str(built["kite"]["low_level_checkpoint_path"])),
            low_level_manipulator="barrett", low_level_use_ema=True, device="cpu")
        adapter = CF3eAdapter(runtime, a.checkpoint, root)
    finally:
        os.chdir(old)
    phase = traces["kite"]["phase"]; N = len(phase); metrics = {}; summary = {}
    limits = traces["kite"]["hand_q_range"]; ranges = limits[:, 1] - limits[:, 0]
    for name, t in traces.items():
        np.savez_compressed(out / f"{name}_trace.npz", **t)
        m = {}
        for prefix, qa, qb in (("requested", t["q_before_world"], t["q_target_world"]),
                               ("tracking", t["q_after_world"], t["q_target_world"])):
            m.update({f"{prefix}_{k}": v for k, v in pose_gap(qa, qb, ranges).items()})
        for suffix, q in (("before", t["q_before_world"]), ("pred", t["q_target_world"]), ("after", t["q_after_world"])):
            m[f"contact_{suffix}_mm"] = contact_distance(adapter, q, t["requested_contacts_world"], t["contact_valid"])
        excess = limit_excess(t["q_target_world"][:, 6:], limits)
        clipping = np.abs(t["requested_native"][:, 6:] - t["executed_ctrl_native"][:, 6:])
        m["joint_limit_excess_max_rad"] = excess.max(1)
        m["actual_clipping_max_rad"] = clipping.max(1)
        m["object_lift_mm"] = (t["object_pose_after"][:, 2] - t["object_pose_before"][0, 2]) * 1000
        m["object_contacts"] = t["object_contacts_at_step_end"]
        metrics[name] = m
        summary[name] = {"success": bool(built[name]["success"][0]),
                         "limit_violating_steps": int((excess.max(1) > 1e-6).sum()),
                         "max_limit_excess_rad": float(excess.max()),
                         "close_phase_clipped_steps": int((clipping[phase == 2].max(1) > 1e-6).sum()),
                         "close_phase_max_clipping_rad": float(clipping[phase == 2].max()),
                         "first_object_contact_step_end": int(np.flatnonzero(m["object_contacts"])[0]) if m["object_contacts"].any() else None,
                         "phases": {PHASES[int(p)]: {k: float(v[phase == p].mean()) for k, v in m.items()} for p in np.unique(phase)}}

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    for row, (key, label) in enumerate((("wrist_mm", "Wrist translation (mm)"), ("wrist_deg", "Wrist rotation (degrees)"), ("joint_max_pct", "Largest finger gap (% joint range)"))):
        for col, prefix in enumerate(("requested", "tracking")):
            ax = axes[row, col]
            for name in traces: ax.plot(metrics[name][f"{prefix}_{key}"], color=COLORS[name], label=name.upper())
            annotate(ax, phase, labels=row == 0); ax.set_ylabel(label)
            if row == 0: ax.set_title("Current state → decoder target" if col == 0 else "Decoder target → actual state after 50 ms", pad=32)
            if row == 0 and col == 0: ax.legend()
    fig.suptitle("Episode 55: requested movement and execution error", fontsize=15)
    fig.savefig(out / "01_pose_tracking.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), layout="constrained")
    for name in traces:
        axes[0].plot(metrics[name]["contact_before_mm"], color=COLORS[name], label=name.upper() + " actual before step")
        axes[0].plot(metrics[name]["contact_pred_mm"], color=COLORS[name], ls="--", alpha=.7, label=name.upper() + " predicted target")
        axes[1].plot(metrics[name]["object_lift_mm"], color=COLORS[name], label=name.upper())
        axes[2].plot(metrics[name]["object_contacts"], color=COLORS[name], label=name.upper())
    for i, label in enumerate(("Mean target-to-hand distance (mm)", "Mug height change (mm)", "Hand–mug contacts at step end")):
        axes[i].set_ylabel(label); annotate(axes[i], phase, labels=i == 0)
    axes[0].legend(ncol=2); axes[0].set_title("Nearest sampled hand surface; geometric diagnostic, not matched-contact success", pad=30)
    fig.suptitle("Episode 55: contact tracking and mug movement", fontsize=15)
    fig.savefig(out / "02_contacts_and_lift.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(13, 11), layout="constrained")
    for j, ax in enumerate(axes.flat):
        for name in traces:
            ax.plot(traces[name]["q_target_world"][:, 6+j], color=COLORS[name], label=name.upper() + " requested")
        ax.plot(traces["cf3e"]["executed_ctrl_native"][:, 6+j], color="black", ls=":", label="CF-3e applied")
        ax.axhline(limits[j, 0], color="#777", ls="--", lw=.7); ax.axhline(limits[j, 1], color="#777", ls="--", lw=.7)
        annotate(ax, phase, labels=j < 2); ax.set_title(str(traces["kite"]["joint_names"][6+j]), pad=23 if j < 2 else 6)
        ax.set_ylabel("Joint target (rad)")
        if j == 0: ax.legend(fontsize=8)
    fig.suptitle("Episode 55: finger commands, applied CF-3e controls and limits", fontsize=15)
    fig.savefig(out / "03_joint_limits.png", dpi=160); plt.close(fig)

    # Offline comparison: both decoders receive identical recorded states and intents.
    seed_base = int(cfg["online_rollout"].get("seed", 0)) + int(cfg["online_rollout"].get("seed_offset", 0)) * 100003
    same_state = {}; replay_errors = {}
    for source_name, t in traces.items():
        predictions = {name: [] for name in traces}
        for i in range(N):
            kwargs = dict(runtime=runtime, latent_action=t["intent"][i], q_prev_shifted=t["q_before"][i:i+1], seed=seed_base+i)
            with torch.inference_mode():
                predictions["kite"].append(rollout._predict_low_level_q_from_saved_latent(**kwargs)[0])
                predictions["cf3e"].append(adapter.predict(**kwargs)[0])
        same_state[source_name] = {}
        for name, rows in predictions.items():
            q = np.asarray(rows); world = q.copy(); world[:, :3] -= t["dataset_shift"]
            dist = contact_distance(adapter, world, t["requested_contacts_world"], t["contact_valid"])
            same_state[source_name][name] = dist
            np.savez_compressed(out / f"{name}_on_{source_name}_states.npz", q_pred=q, q_target_world=world,
                                q_before=t["q_before"], intent=t["intent"], contact_distance_mm=dist)
            if name == source_name:
                gap = pose_gap(world, t["q_target_world"], ranges)
                replay_errors[name] = {k: float(v.max()) for k, v in gap.items()}
                assert max(replay_errors[name].values()) < .001, replay_errors
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    for ax, source_name in zip(axes, traces):
        for name in traces: ax.plot(same_state[source_name][name], color=COLORS[name], label=name.upper() + " predicted target")
        annotate(ax, phase, labels=True); ax.set_title(f"Both decoders on {source_name.upper()}'s recorded states", pad=30)
        ax.set_ylabel("Mean target-to-hand distance (mm)"); ax.legend()
    fig.suptitle("Same-state comparison (offline predictions; no new simulation)", fontsize=15)
    fig.savefig(out / "04_same_state.png", dpi=160); plt.close(fig)

    delta = metrics["cf3e"]["contact_before_mm"] - metrics["kite"]["contact_before_mm"]
    summary["first_sustained_contact_gap"] = {"definition": "CF-3e minus KITE actual-before distance >5 mm for 3 consecutive steps; descriptive threshold, not training support boundary",
                                               "step": first_sustained(delta, 5, 3)}
    summary["same_state_mean_contact_mm"] = {s: {n: float(v.mean()) for n, v in d.items()} for s, d in same_state.items()}
    summary["replay_max_errors"] = replay_errors
    summary["checkpoint_sha256"] = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    summary["trace_consistency_checks_passed"] = True
    summary["phase_starts"] = {PHASES[int(phase[i])]: int(i) for i in range(N) if i == 0 or phase[i] != phase[i-1]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    rows = [dict(decoder=name, step=i, time_s=float(t["time_before"][i]), phase=PHASES[int(phase[i])],
                 **{k: float(v[i]) for k, v in metrics[name].items()}) for name, t in traces.items() for i in range(N)]
    with (out / "per_step.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k: v for k, v in summary.items() if k not in traces}, indent=2))


if __name__ == "__main__":
    main()
