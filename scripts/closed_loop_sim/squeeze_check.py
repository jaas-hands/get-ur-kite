"""Squeeze check (analysis only; NOT part of any predeclared readout; docs/squeeze_check.md).

Question (Aryan, 2026-12-02): at and after first touch, does KITE command its fingers PAST the contact pose (into the object,
which makes grip force), while our J1 decoders command about the contact pose itself? Read-only on existing traces.

Per run directory <runs>/<hand>/<row>/<ep>/ (execution_trace.npz, rollout_trace.npz, scores_placing_<hand>.json):
  t0     first touch = probe A's definition (probe_a/readout.py run_metrics): first control step whose
         execution_trace.object_contacts_at_step_end > 0 (hand-object MuJoCo contacts with dist <= 0 at the step's end).
  window t0 .. t0+15 (16 control steps, cut at the last completed step); "pre" = step t0-1.
  gap    closing-signed commanded-minus-executed finger angle (deg), mean over the hand's flexion joints (probe A's FLEX
         sets; closing = increasing angle on every one of them): requested_native[t] (the action passed to env.step at
         step t = low_level_q_target_world[t], checked) minus q_after_world[t] (robot q at the end of step t, i.e. what the
         25 physics substeps of that command reached). Positive = the command is further closed than where the finger got.
         gap_max: the same but the MAX over the flexion joints (the most-blocked joint) instead of the mean.
         gap_ctrl: the same with executed_ctrl_native (the actuator ctrl after the step, after any ctrl-range clamp).
  pen    commanded penetration (mm): the run's own MuJoCo scene rebuilt from KITE's config with the episode's object;
         robot qpos set to the commanded pose (requested_native[t]: wrist + fingers), object free joint to
         object_pose_after[t]; mj_kinematics; min mj_geomDistance over the (hand geom, object geom) pairs MuJoCo's
         collision pipeline can collide (contype / conaffinity bitmasks, body-pair excludes; distmax 50 mm); pen = -min distance in mm (positive = inside the object; -50 = nothing within 50 mm).
         pen_exec: same with the executed pose q_after_world[t] (checked against the sim's own
         hand_object_min_dist_at_step_end on contact steps: check_max_abs_mm). pen_fing: executed wrist + commanded fingers
         (the fingers' own share of the commanded penetration).
Per episode: window means (gap, gap_ctrl, pen, pen_exec, pen_fing) and the pre-touch step's values. Episodes without a
touch are counted and left out.

    python squeeze_check.py --runs DIR --cfg HAND=<KITE hydra config.yaml of a run of that hand> ... --out OUT_DIR
           [--hands wuji barrett] [--rows kite bnew_tail_s0 ...] [--workers 4]
Run with KITE's environment (env.sh) from the KITE root. Writes OUT_DIR/per_episode.csv and OUT_DIR/summary.json.
"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

FLEX = {"barrett": [6, 7, 9, 10, 12, 13],
        "wuji": [10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 8, 9],
        "allegro": [7, 8, 9, 11, 12, 13, 15, 16, 17, 20, 21]}  # = probe_a/readout.py FLEX (closing = increasing angle)
WIN, DMAX = 16, 0.05
_ENV = {}


def scene(cfg_path, obj):
    key = (cfg_path, obj)
    if key not in _ENV:
        import mujoco
        from omegaconf import OmegaConf
        from experiment.tabletop_sim.factory import build_env_from_config
        from experiment.rollout_gt_contacts import _config_with_active_object
        env = build_env_from_config(_config_with_active_object(OmegaConf.load(cfg_path), obj), backend="raw")
        m = env.model; d = mujoco.MjData(m)
        _ENV[key] = (m, d)
    return _ENV[key]


class Dist:
    def __init__(self, m, d, qids):
        import mujoco
        self.mj, self.m, self.d, self.qids = mujoco, m, d, np.asarray(qids)
        joints = [int(np.flatnonzero(m.jnt_qposadr == a)[0]) for a in qids]
        roots = set(m.body_rootid[m.jnt_bodyid[joints]].tolist()); oroot = m.body_rootid[m.body("task_object").id]
        col = lambda g: m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0  # noqa: E731
        self.RG = np.array([g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] in roots and col(g)])
        self.OG = np.array([g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == oroot and col(g)])
        oj = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == oroot]
        assert len(oj) == 1 and m.jnt_type[oj[0]] == mujoco.mjtJoint.mjJNT_FREE
        self.oa = m.jnt_qposadr[oj[0]]; self.ft = np.zeros(6)
        # only pairs MuJoCo's collision pipeline can collide: (contype_a & conaffinity_b) | (contype_b & conaffinity_a),
        # and not an excluded body pair (a geom that never collides with the object cannot press on it)
        ex = {(int(b1), int(b2)) for b1, b2 in zip(m.exclude_signature >> 16, m.exclude_signature & 0xFFFF)} if m.nexclude else set()
        ok = lambda g1, g2: bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) | (m.geom_contype[g2] & m.geom_conaffinity[g1])) and \
            (int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])) not in ex and (int(m.geom_bodyid[g2]), int(m.geom_bodyid[g1])) not in ex  # noqa: E731
        self.pair = np.array([[ok(g1, g2) for g2 in self.OG] for g1 in self.RG])

    def __call__(self, qrob, opose):
        m, d = self.m, self.d
        d.qpos[:] = m.qpos0; d.qpos[self.qids] = qrob; d.qpos[self.oa:self.oa + 7] = opose
        self.mj.mj_kinematics(m, d)
        gp = d.geom_xpos; rb = m.geom_rbound
        cen = np.linalg.norm(gp[self.RG][:, None] - gp[self.OG][None], axis=2) - rb[self.RG][:, None] - rb[self.OG][None]
        best = DMAX
        for i, j in zip(*np.nonzero((cen < DMAX) & self.pair)):  # collidable pairs, bounding-sphere prefilter; exact distance
            best = min(best, self.mj.mj_geomDistance(m, d, int(self.RG[i]), int(self.OG[j]), DMAX, self.ft))
        return best


def episode(hand, row, d, cfg):
    sf = list(d.glob("scores_placing_*.json"))
    if not (d / "done").exists() or (d / "done").read_text().strip() != "rc=0" or not sf:
        return {"hand": hand, "row": row, "ep": int(d.name), "status": "crashed"}
    e = json.loads(sf[0].read_text())["episodes"][0]
    ex = np.load(d / "execution_trace.npz"); rt = np.load(d / "rollout_trace.npz", allow_pickle=False)
    n = int(rt["completed_steps"][0]); c = ex["object_contacts_at_step_end"][:n] > 0
    base = {"hand": hand, "row": row, "ep": int(d.name), "object": str(rt["object_id"][0]), "success": int(bool(e["success"]))}
    if not c.any():
        return {**base, "status": "no_touch"}
    t0 = int(np.argmax(c)); win = list(range(t0, min(n, t0 + WIN))); F = FLEX[hand]
    req, qa, ctrl = ex["requested_native"][:n].astype(np.float64), ex["q_after_world"][:n].astype(np.float64), ex["executed_ctrl_native"][:n]
    assert np.array_equal(ex["requested_native"][:n], rt["low_level_q_target_world"][:n]), "requested_native != low_level_q_target_world"
    gap = np.degrees((req[:, F] - qa[:, F]).mean(1)); gapc = np.degrees((ctrl[:, F] - qa[:, F]).mean(1))
    gapx = np.degrees((req[:, F] - qa[:, F]).max(1))  # the most-blocked flexion joint (a mean over 14 / 6 joints dilutes it)
    m, dd = scene(cfg, base["object"]); D = Dist(m, dd, ex["qpos_indices"]); ob = rt["object_pose_after"][:n].astype(np.float64)
    pen = lambda q, t: -1000 * D(q, ob[t])  # noqa: E731
    steps = ([t0 - 1] if t0 > 0 else []) + win
    P = {t: (pen(req[t], t), pen(qa[t], t), pen(np.concatenate([qa[t, :6], req[t, 6:]]), t)) for t in steps}
    md = ex["hand_object_min_dist_at_step_end"][:n]
    chk = [abs(-P[t][1] - 1000 * md[t]) for t in win if np.isfinite(md[t])]
    r = {**base, "status": "ok", "t0": t0, "n_win": len(win),
         "gap": float(gap[win].mean()), "gap_ctrl": float(gapc[win].mean()), "gap_max": float(gapx[win].mean()),
         "pen": float(np.mean([P[t][0] for t in win])), "pen_exec": float(np.mean([P[t][1] for t in win])),
         "pen_fing": float(np.mean([P[t][2] for t in win])),
         "gap_pre": float(gap[t0 - 1]) if t0 > 0 else None, "gap_max_pre": float(gapx[t0 - 1]) if t0 > 0 else None, "pen_pre": float(P[t0 - 1][0]) if t0 > 0 else None,
         "check_max_abs_mm": float(max(chk)) if chk else None}
    return r


def job(a):
    hand, row, runs, cfg = a
    base = Path(runs) / hand / row
    return [episode(hand, row, d, cfg) for d in sorted(base.glob("*"), key=lambda p: int(p.name)) if d.is_dir()]


def q(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))} if v else {"n": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True); ap.add_argument("--cfg", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hands", nargs="+", default=["wuji", "barrett"])
    ap.add_argument("--rows", nargs="+", default=["kite", "bnew_tail_s0", "bw1_s2_100k_raw", "bw1_s3_100k_raw", "bw1pf_s2", "bw1pf_s3", "bw1cl_s2", "bw1cl_s3"])
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    cfgs = dict(x.split("=", 1) for x in a.cfg); sys.path.insert(0, os.getcwd()); sys.path.insert(0, str(Path.cwd() / "experiment"))
    jobs = [(h, r, a.runs, cfgs[h]) for h in a.hands for r in a.rows]
    with Pool(a.workers) as p:
        res = [x for out in p.map(job, jobs) for x in out]
    a.out.mkdir(parents=True, exist_ok=True)
    keys = ["hand", "row", "ep", "object", "success", "status", "t0", "n_win", "gap", "gap_ctrl", "gap_max", "pen", "pen_exec", "pen_fing", "gap_pre", "gap_max_pre", "pen_pre", "check_max_abs_mm"]
    with open(a.out / "per_episode.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r.get(k) for k in keys}) for r in res]
    S = {}
    for h in a.hands:
        for r in a.rows:
            R = [x for x in res if x["hand"] == h and x["row"] == r]; ok = [x for x in R if x["status"] == "ok"]
            s = {"n": len(R), "touched": len(ok), "no_touch": sum(x["status"] == "no_touch" for x in R), "crashed": sum(x["status"] == "crashed" for x in R),
                 "check_max_abs_mm": max([x["check_max_abs_mm"] for x in ok if x["check_max_abs_mm"] is not None], default=None)}
            for grp, G in (("all", ok), ("success", [x for x in ok if x["success"]]), ("failure", [x for x in ok if not x["success"]])):
                s[grp] = {k: q([x[k] for x in G]) for k in ("gap", "gap_ctrl", "gap_max", "pen", "pen_exec", "pen_fing", "gap_pre", "gap_max_pre", "pen_pre")}
            S[f"{h}/{r}"] = s
    (a.out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps({k: {"touched": v["touched"], "gap": v["all"]["gap"], "pen": v["all"]["pen"]} for k, v in S.items()}, indent=1))


if __name__ == "__main__":
    main()
