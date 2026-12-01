"""Per-step contact lag of one live-sim run, any floating hand (KITE or a J1 decoder).

    python scripts/closed_loop_sim/contact_lag.py --run OUT     (OUT from demo_task_j1.py / demo_task.py with --trace)

contact_before_mm[k]: mean distance (mm) from each valid requested contact point of control step k to the nearest of
the hand's 4096 surface-template points, with the hand at KITE's recorded input state of step k (world frame). This
is Janice's analyze_oracle_trace.py contact_distance (cf3e-evaluation @ 00341fe), same contacts, same surface points,
made hand-agnostic (the hand's bank comes from getkite.closed_loop.j1_rollout_adapter.hand_bank). Also
contact_pred_mm (at the target KITE executed) and object_contacts (execution_trace.npz, when present).
Writes OUT/lag/per_step.csv and OUT/lag/summary.json (steps 5-35: mean, max, first step >= 40 mm).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from getkite.closed_loop.j1_rollout_adapter import hand_bank, wrist_matrix


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@torch.no_grad()
def contact_distance(bank, nj, q_world, contacts, valid):
    q = np.asarray(q_world, dtype=np.float32)
    qc = torch.zeros((len(q), bank.coord_valid.shape[1])); qc[:, :nj] = torch.from_numpy(q[:, 6:])
    r = torch.zeros(len(q), dtype=torch.long)
    RR, tt = bank.fk(r, bank.expand(r, qc), torch.from_numpy(wrist_matrix(q)).float(), torch.from_numpy(q[:, :3]))
    points, _ = bank.points(r, RR, tt, torch.arange(int(bank.n_points[0])).expand(len(r), -1))
    out = []
    for p, c, keep in zip(points.numpy(), contacts, valid):
        if not keep.any():
            raise ValueError("No valid target contact at this step")
        out.append(cKDTree(p).query(c[keep, :3])[0].mean() * 1000)
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    a = ap.parse_args(); run = a.run.resolve()
    from getkite.kite_bridge import add_kite_to_path
    root = add_kite_to_path()
    from experiment import rollout_gt_contacts as rollout
    built = load_npz(run / "rollout_trace.npz")
    assert len(built["source_indices"]) == 1 and not any(str(e) for e in built["error_messages"])
    assert str(built["proprio_source"]) == "executed"
    n = int(built["completed_steps"][0])
    cfg = json.loads((run / next(p.name for p in run.glob("scores_*.json"))).read_text())
    cfg_name = next(x.split("=", 1)[1] for x in cfg["args"] if x.startswith("--config-name="))
    nh = cfg_name.split("object_suite_", 1)[-1]  # NH hands: object_suite_nh_<h> -> manipulator nh_<h>_right
    manip = cfg_name.rsplit("_", 1)[-1]
    manip = f"{nh}_right" if nh.startswith("nh_") else {"barrett": "barrett", "wuji": "wujihand_right", "allegro": "allegro_right"}[manip]
    old = Path.cwd(); os.chdir(root)
    try:
        runtime = rollout._load_online_low_level_runtime(
            low_level_config_path=Path(str(built["low_level_config_path"])),
            low_level_checkpoint_path=Path(str(built["low_level_checkpoint_path"])),
            low_level_manipulator=manip, low_level_use_ema=True, device="cpu")
        bank, desc, _, expand = hand_bank(runtime, root)
    finally:
        os.chdir(old)
    source = torch.load(str(built["contact_source_pt_path"]), map_location="cpu", weights_only=False)
    ep = int(built["contact_episode_indices"][0]); ends = source["episode_ends"]
    sl = slice(int(ends[ep - 1]) if ep else 0, int(ends[ep]))
    data = source["data"]
    cloud_world = data["contact_action_world"][sl].numpy()
    valid = data["contact_action_valid_mask"][sl].numpy().astype(bool)
    assert len(cloud_world) == n, (len(cloud_world), n)
    nj = len(desc.coords)
    sel = (lambda q: q) if expand is None else (  # NH: the bank's independent coordinates of KITE's full joint vector
        lambda q: np.concatenate((np.asarray(q)[:, :6], np.asarray(q)[:, 6:][:, expand["idx"]]), axis=1))
    before = contact_distance(bank, nj, sel(built["low_level_q_input_world"]), cloud_world, valid)
    pred = contact_distance(bank, nj, sel(built["low_level_q_target_world"]), cloud_world, valid)
    contacts = np.full(n, -1)
    if (run / "execution_trace.npz").exists():
        sensed = load_npz(run / "execution_trace.npz")
        np.testing.assert_allclose(sensed["q_before_world"], built["low_level_q_input_world"], atol=1e-7)
        contacts = sensed["object_contacts_at_step_end"]
    phase = data["phase"][sl].numpy().reshape(-1)
    (run / "lag").mkdir(exist_ok=True)
    with open(run / "lag" / "per_step.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["step", "phase", "contact_before_mm", "contact_pred_mm", "object_contacts"])
        for k in range(n):
            w.writerow([k, int(phase[k]), float(before[k]), float(pred[k]), int(contacts[k])])
    win = before[5:36]
    first = next((k for k in range(5, min(36, n)) if before[k] >= 40), None)
    summary = {"manipulator": manip, "episode": int(built["source_indices"][0]), "steps": n,
               "success": bool(built["success"][0]), "lag_5_35": {"mean": float(win.mean()), "max": float(win.max()),
                                                                  "first_ge_40": first}}
    (run / "lag" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(main())
