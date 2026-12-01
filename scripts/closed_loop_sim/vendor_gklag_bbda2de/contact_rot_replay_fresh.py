# ADAPTED COPY of barrett_contact_rot_replay.py (vendored, unmodified, sha256 c23080a1...c352): object from the
# scores file, j1_* file names, --hand barrett|wuji, raw decoded vectors kept in frames.json. Evaluation only.
"""Barrett contact-frame wrist-rotation replay (CONFIRM ONLY; evaluation, no training, nothing selected; 2026-11-30).

Companion of diagnostics/wrist_rot_diag.py (the synthetic, task-free measurement). This one only checks that the
synthetic picture matches what happens near contact in the Objects-Placing live sim (KITE's test episodes; used here for
looking only, never for training or checkpoint choice).

For every recorded decoder call of a live Barrett run (states the run actually visited), the SAME input (KITE's saved
oracle latent + the measured pre-step state, KITE's dataset-shifted frame) is decoded by KITE's released Barrett head and
by each J1 decoder (Aryan's hand-agnostic adapter, getkite.closed_loop.j1_rollout_adapter, j1adapter-4fcfdce). Frames: the
window from 8 steps before to 4 steps after the first step with object contact. Per decoder and frame:
  rot_vs_kite_deg   angle between the decoder's and KITE's commanded wrist rotation (same input)
  axis              its axis in KITE's commanded hand frame (Barrett: x / y / z of the palm frame)
  step_rot_deg      how far the decoder rotates the wrist from the input state in this call (KITE for reference)
Multi-start (KITE and the listed decoders): the input wrist Euler angles + N(0, (5 deg)^2), M = 8: within-frame spread and
a 2-cluster split (> 15 deg apart, both clusters >= 2) = does the start pick between rotations?
Extension (same inputs): wrist position vs KITE (mm); translation step size and gain_t = projection of the decoder's step
onto KITE's step / |KITE step|^2 (1 = KITE's step; < 1 = shorter); Barrett flexion joints (j12 j13 j22 j23 j32 j33): signed
mean difference vs KITE (deg; + = more flexed, Barrett flexion opens at 0) and gain_flex along KITE's finger step; spread.
Also checks that re-decoding with the run's own checkpoint reproduces its logged command (max |dq|).

    python barrett_contact_rot_replay.py --runs DIR [DIR ...] --dec name=ckpt ... [--multistart name ...] --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

OBJ_BINS = [(0, 16, "pudding"), (17, 33, "bowl"), (34, 50, "meat"), (51, 67, "mug"), (68, 83, "sugar"), (84, 99, "mustard")]
PRE, POST, M, SPLIT = 8, 4, 8, 15.0
FLEX, SPREAD = [6, 7, 9, 10, 12, 13], [8, 11]

# --- adaptation (fresh s2000000 set; vendored original unmodified next to this file) ---
# Hand config. Barrett: the original indices. Wuji (wujihand_right, joint order = the adapter's j1_adapter.json
# joint_order: 6 wrist dofs, then right_finger{1..5}_joint{1..4}). From right_floating.urdf: for fingers 2-5, joint1
# (axis y, 0..1.56 rad) is MCP flexion, joint2 (axis x, +-0.37 rad) is abduction, joints 3-4 (axis y) are flexion;
# finger1 is the thumb (joint1/joint2 = opposition/rotation, joints 3-4 = flexion).
#   FLEX   = fingers 2-5 joints 1,3,4 + thumb joints 3,4 (+ = more flexed; all upper limits ~1.56 rad)
#   SPREAD = fingers 2-5 joint 2 (abduction); thumb joints 1-2 are in neither set.
# Palm frame of the wujihand = the wrist (virtual yaw) frame: x = palm normal (side the fingers curl to), y = across
# the palm (finger flexion axis), z = along the fingers.
HAND_CFG = {
    "barrett": {"FLEX": [6, 7, 9, 10, 12, 13], "SPREAD": [8, 11], "scores": "scores_placing_barrett.json",
                "results": "kite_results_placing_barrett.npz", "axes": "Barrett palm frame x / y / z (as the original)"},
    "wuji": {"FLEX": [10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 8, 9], "SPREAD": [11, 15, 19, 23],
             "scores": "scores_placing_wuji.json", "results": "kite_results_placing_wuji.npz",
             "axes": "wujihand palm frame: x = palm normal (finger-curl side), y = across the palm (flexion axis), z = along the fingers"},
}
OBJ_SHORT = {"008_pudding_box": "pudding", "024_bowl": "bowl", "010_potted_meat_can": "meat", "025_mug": "mug",
             "004_sugar_box": "sugar", "006_mustard_bottle": "mustard"}


def set_hand(hand):
    global FLEX, SPREAD, HAND
    HAND = HAND_CFG[hand]; FLEX, SPREAD = HAND["FLEX"], HAND["SPREAD"]
  # Barrett action order: j32 j33 j11 j12 j13 j21 j22 j23 after the 6 wrist dofs


def obj_of(ep):
    return next(n for lo, hi, n in OBJ_BINS if lo <= ep <= hi)


def wrist(q):
    return Rotation.from_euler("XYZ", np.asarray(q)[..., 3:6].reshape(-1, 3)).as_matrix()


def rel(Ra, Rb):
    """Angle (deg) and axis (in a's frame) of Ra^T Rb."""
    rv = Rotation.from_matrix(np.einsum("bji,bjk->bik", Ra, Rb)).as_rotvec()
    ang = np.linalg.norm(rv, axis=1)
    return np.rad2deg(ang), rv / np.maximum(ang, 1e-9)[:, None]


def split2(Rs):
    """2-means over rotations Rs (m,3,3): separation (deg) and smaller cluster size."""
    m = len(Rs)
    D = np.array([[rel(Rs[i:i + 1], Rs[j:j + 1])[0][0] for j in range(m)] for i in range(m)])
    i, j = np.unravel_index(D.argmax(), D.shape)
    lab = (D[:, j] < D[:, i]).astype(int)
    for _ in range(5):
        if lab.sum() in (0, m):
            return 0.0, 0
        C = [Rotation.from_matrix(Rs[lab == k]).mean().as_matrix() for k in (0, 1)]
        new = (np.array([rel(C[1][None], R[None])[0][0] for R in Rs]) < np.array([rel(C[0][None], R[None])[0][0] for R in Rs])).astype(int)
        if (new == lab).all():
            break
        lab = new
    if lab.sum() in (0, m):
        return 0.0, 0
    C = [Rotation.from_matrix(Rs[lab == k]).mean().as_matrix() for k in (0, 1)]
    return float(rel(C[0][None], C[1][None])[0][0]), int(min(lab.sum(), m - lab.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--dec", nargs="+", required=True)
    ap.add_argument("--multistart", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    ap.add_argument("--pre", type=int, default=PRE)
    ap.add_argument("--post", type=int, default=POST)
    ap.add_argument("--hand", choices=list(HAND_CFG), default="barrett")
    ap.add_argument("--merge", type=Path, nargs="*", default=None,  # adaptation: summarise chunk outputs (frames.json + summary.json)
                    help="instead of decoding, merge the frames.json of these chunk output dirs and summarise them")
    a = ap.parse_args()
    set_hand(a.hand)
    print("hand", a.hand, "FLEX idx", FLEX, "SPREAD idx", SPREAD, flush=True)
    if a.merge:  # adaptation: chunks run as separate processes (a long single process slowed ~40x on Wuji), merged here
        rows, selfcheck = [], {}
        for d in a.merge:
            rows += json.loads((d / "frames.json").read_text())
            for k, v in json.loads((d / "summary.json").read_text())["selfcheck_max_abs_dq"].items():
                selfcheck.setdefault(k, []).append(v)
        decs = {n: None for n, _ in (x.split("=", 1) for x in a.dec)}
    else:
        from getkite.closed_loop.j1_rollout_adapter import J1RolloutAdapter
        from getkite.kite_bridge import add_kite_to_path
        root = add_kite_to_path()
        from experiment import rollout_gt_contacts as rollout
        ep0 = sorted(a.runs[0].glob("ep*/" + HAND["results"]))[0]
        built = np.load(ep0, allow_pickle=True)
        old = Path.cwd(); os.chdir(root)
        try:
            rt = rollout._load_online_low_level_runtime(
                low_level_config_path=Path(str(built["low_level_config_path"])), low_level_checkpoint_path=Path(str(built["low_level_checkpoint_path"])),
                low_level_manipulator=str(built["low_level_manipulator"]), low_level_use_ema=True, device="cpu")
            decs = {n: J1RolloutAdapter(rt, Path(c).resolve(), root) for n, c in (x.split("=", 1) for x in a.dec)}
        finally:
            os.chdir(old)
        ck_of = {str(Path(c).resolve()): n for n, c in (x.split("=", 1) for x in a.dec)}

        def decode(name, z, q):
            if name == "kite":
                return rollout._predict_low_level_q_from_saved_latent(runtime=rt, latent_action=z, q_prev_shifted=q, seed=0)[0]
            return decs[name].predict(runtime=rt, latent_action=z, q_prev_shifted=q, seed=0)[0]

        rng = np.random.default_rng(5)
        names = ["kite"] + list(decs)
        rows, selfcheck = [], {}
        for run in a.runs:
            own = json.loads((sorted(run.glob("ep*/cf3e_adapter.json")) or sorted(run.glob("ep*/j1_adapter.json")))[0].read_text())["checkpoint"]
            own_name = ck_of.get(str(Path(own).resolve()))
            for epd in sorted(run.glob("ep[0-9][0-9]")):
                ep = int(epd.name[2:])
                if a.episodes is not None and ep not in a.episodes:
                    continue
                sc = epd / HAND["scores"]
                act, tr = epd / "cf3e_actions.npz", epd / "execution_trace.npz"
                if not act.exists():
                    act = epd / "j1_actions.npz"
                if not (sc.exists() and act.exists() and tr.exists()):
                    continue
                A, T = np.load(act), np.load(tr)
                _e = json.loads(sc.read_text())["episodes"][0]; succ = bool(_e["success"]); obj = OBJ_SHORT[_e["object_id"]]
                oc = T["object_contacts_at_step_end"]
                first = int(np.argmax(oc > 0)) if (oc > 0).any() else None
                if first is None:
                    continue
                for t in range(max(0, first - a.pre), min(len(oc), first + a.post + 1)):
                    q, z = A["q_before"][t:t + 1], A["intent"][t:t + 1]
                    out = {n: decode(n, z, q) for n in names}
                    if own_name:
                        selfcheck.setdefault(run.name, []).append(float(np.abs(out[own_name] - A["q_pred"][t]).max()))
                    Rk = wrist(out["kite"][None])
                    qk = out["kite"]
                    sk_t, sk_j = (qk[:3] - q[0, :3]) * 1000, qk[FLEX] - q[0, FLEX]
                    row = {"run": run.name, "ep": ep, "obj": obj, "success": succ, "t": t, "rel_first_contact": t - first,
                           "kite_step_rot_deg": float(rel(wrist(q), Rk)[0][0]), "kite_step_t_mm": float(np.linalg.norm(sk_t)),
                           "kite_step_flex_deg": float(np.rad2deg(np.abs(sk_j).mean())), "flex_state_deg": float(np.rad2deg(q[0, FLEX].mean()))}
                    for n in decs:
                        ang, ax = rel(Rk, wrist(out[n][None]))
                        row[f"{n}_rot_vs_kite_deg"] = float(ang[0]); row[f"{n}_axis"] = ax[0].round(4).tolist()
                        row[f"{n}_step_rot_deg"] = float(rel(wrist(q), wrist(out[n][None]))[0][0])
                        qd = out[n]
                        sd_t, sd_j = (qd[:3] - q[0, :3]) * 1000, qd[FLEX] - q[0, FLEX]
                        row[f"{n}_pos_vs_kite_mm"] = float(np.linalg.norm(sd_t - sk_t))
                        row[f"{n}_step_t_mm"] = float(np.linalg.norm(sd_t))
                        row[f"{n}_gain_t"] = float(sd_t @ sk_t / (sk_t @ sk_t)) if np.linalg.norm(sk_t) > 1.0 else None
                        row[f"{n}_flex_diff_deg"] = float(np.rad2deg((qd[FLEX] - qk[FLEX]).mean()))
                        row[f"{n}_flex_absdiff_deg"] = float(np.rad2deg(np.abs(qd[FLEX] - qk[FLEX]).mean()))
                        row[f"{n}_gain_flex"] = float(sd_j @ sk_j / (sk_j @ sk_j)) if np.rad2deg(np.abs(sk_j).mean()) > 0.5 else None
                        row[f"{n}_spread_diff_deg"] = float(np.rad2deg((qd[SPREAD] - qk[SPREAD]).mean()))
                    for n in ["kite"] + [m for m in a.multistart if m in decs]:
                        Rs = []
                        for _ in range(M):
                            qq = q.copy(); qq[0, 3:6] += np.deg2rad(5.0) * rng.standard_normal(3)
                            Rs.append(wrist(decode(n, z, qq)[None])[0])
                        Rs = np.stack(Rs)
                        mean = Rotation.from_matrix(Rs).mean().as_matrix()
                        sep, small = split2(Rs)
                        row[f"{n}_ms_spread_deg"] = float(rel(np.repeat(mean[None], M, 0), Rs)[0].mean())
                        row[f"{n}_ms_split"] = bool(sep > SPLIT and small >= 2); row[f"{n}_ms_sep_deg"] = sep
                        row[f"{n}_ms_mean_vs_kite_deg"] = float(rel(Rk, mean[None])[0][0])
                    row["q_in"] = q[0].tolist(); row["q_out"] = {n: np.asarray(v).tolist() for n, v in out.items()}
                    rows.append(row)
                print(run.name, epd.name, "first contact", first, "success", succ, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "frames.json").write_text(json.dumps(rows))
    summ = {"adaptation": {"hand": a.hand, "FLEX": FLEX, "SPREAD": SPREAD, "axes": HAND["axes"]}, "doc": __doc__.split("\n")[0], "window": [-a.pre, a.post], "selfcheck_max_abs_dq": {k: max(v) for k, v in selfcheck.items()}, "by": {}}
    for run in sorted({r["run"] for r in rows}):
        R = [r for r in rows if r["run"] == run]
        for n in decs:
            key = f"{n}_rot_vs_kite_deg"
            def agg(sel):
                v = np.array([r[key] for r in sel])
                if not len(v):
                    return None
                ax = np.abs(np.array([r[f"{n}_axis"] for r in sel]))
                w = v / max(v.sum(), 1e-9)
                return {"n": int(len(v)), "mean": round(float(v.mean()), 2), "p50": round(float(np.median(v)), 2), "p90": round(float(np.percentile(v, 90)), 2),
                        "share_gt15": round(float((v > 15).mean()), 3), "share_gt30": round(float((v > 30).mean()), 3),
                        "axis_share_xyz_weighted": (w[:, None] * ax ** 2).sum(0).round(3).tolist()}
            d = {"all": agg(R), "at_first_contact": agg([r for r in R if r["rel_first_contact"] == 0]),
                 "pre_contact": agg([r for r in R if r["rel_first_contact"] < 0]), "post_contact": agg([r for r in R if r["rel_first_contact"] > 0]),
                 "success_eps": agg([r for r in R if r["success"]]), "failed_eps": agg([r for r in R if not r["success"]]),
                 "by_obj": {o: agg([r for r in R if r["obj"] == o]) for _, _, o in OBJ_BINS}}
            def agg2(sel):
                if not sel:
                    return None
                f = lambda k: [r[k] for r in sel if r.get(k) is not None]  # noqa: E731
                med = lambda v: round(float(np.median(v)), 3) if len(v) else None  # noqa: E731
                mean = lambda v: round(float(np.mean(v)), 3) if len(v) else None  # noqa: E731
                return {"n": len(sel), "pos_vs_kite_mm_mean": mean(f(f"{n}_pos_vs_kite_mm")), "step_t_mm_mean": mean(f(f"{n}_step_t_mm")),
                        "kite_step_t_mm_mean": mean(f("kite_step_t_mm")), "gain_t_median": med(f(f"{n}_gain_t")),
                        "flex_diff_deg_mean": mean(f(f"{n}_flex_diff_deg")), "flex_absdiff_deg_mean": mean(f(f"{n}_flex_absdiff_deg")),
                        "gain_flex_median": med(f(f"{n}_gain_flex")), "spread_diff_deg_mean": mean(f(f"{n}_spread_diff_deg")),
                        "step_rot_deg_mean": mean(f(f"{n}_step_rot_deg")), "kite_step_rot_deg_mean": mean(f("kite_step_rot_deg"))}
            ph = {"approach(<-3)": [r for r in R if r["rel_first_contact"] < -3], "pre(-3..-1)": [r for r in R if -3 <= r["rel_first_contact"] < 0],
                  "contact(0..2)": [r for r in R if 0 <= r["rel_first_contact"] <= 2], "after(>2)": [r for r in R if r["rel_first_contact"] > 2]}
            d["pos_fingers"] = {k: agg2(v) for k, v in ph.items()}
            d["pos_fingers_success"] = {k: agg2([r for r in v if r["success"]]) for k, v in ph.items()}
            d["pos_fingers_failed"] = {k: agg2([r for r in v if not r["success"]]) for k, v in ph.items()}
            summ["by"].setdefault(run, {})[n] = d
        ms = {}
        for n in ["kite"] + a.multistart:
            if f"{n}_ms_spread_deg" in R[0]:
                ms[n] = {"spread_deg": round(float(np.mean([r[f"{n}_ms_spread_deg"] for r in R])), 2),
                         "share_split": round(float(np.mean([r[f"{n}_ms_split"] for r in R])), 3),
                         "mean_vs_kite_deg": round(float(np.mean([r[f"{n}_ms_mean_vs_kite_deg"] for r in R])), 2)}
        summ["by"][run]["_multistart"] = ms
        summ["by"][run]["_kite_step_rot_deg_mean"] = round(float(np.mean([r["kite_step_rot_deg"] for r in R])), 2)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
