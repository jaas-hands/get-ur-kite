# ADAPTED COPY of barrett_divergence.py (vendored, unmodified, sha256 ad4de9f6...a83b): --hand barrett|wuji. Evaluation only.
"""Where does a decoder's Barrett path leave KITE's, and does that predict LIFT failure? (LOOKING ONLY; 2026-11-30)

Reads existing live-sim traces of the same Objects-Placing episodes (KITE test episodes; used for looking only, never for
training or checkpoint choice): one run of the decoder under study (B-new + tail s0) and one of KITE's released decoder.
The sim is deterministic per episode, so both runs start from the same state and see the same oracle contacts.

Per episode, per step t (measured robot state before the step, world frame, rollout_trace low_level_q_input_world):
  d_pos[t]   wrist position difference to KITE's run (mm)
  d_rot[t]   wrist rotation difference (deg)
  d_flex[t]  mean Barrett flexion difference (deg; + = the decoder's fingers more closed)
  onset10 / onset20   first step from which d_pos > X mm or d_rot > X deg holds for 3 consecutive steps
  touch      first step with hand-object contact (execution_trace; fallback: object moved > 2 mm / 2 deg from its
             settled pose at step 8)
  close      first step at or after touch where mean flexion exceeds its value at touch by 5 deg (each run)
  obj_mm_at_close    object displacement (mm / deg) between touch and close (pushing before the hand closes)
  lift_mm    maximum object height gain after touch
Readouts: success vs failed episodes of the decoder (medians, Mann-Whitney AUC of each quantity for predicting failure),
the same restricted to episodes KITE solved, and per object. Descriptive only; nothing is tuned or selected on it.

    python barrett_divergence.py --run DIR --kite DIR --out OUT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import mannwhitneyu

FLEX = [6, 7, 9, 10, 12, 13]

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
SETTLE, CLOSE_DEG = 8, 5.0


def load(epd):
    tr = np.load(epd / "rollout_trace.npz", allow_pickle=True)
    sc = json.loads((epd / HAND["scores"]).read_text())["episodes"][0]
    return {"q": tr["low_level_q_input_world"].astype(np.float64), "ob": tr["object_pose_before"].astype(np.float64),
            "oa": tr["object_pose_after"].astype(np.float64), "success": bool(sc["success"]), "obj": sc["object_id"],
            "lift_done": sc.get("stage_done_s", {}).get("lift") is not None,
            "contacts": np.load(epd / "execution_trace.npz")["object_contacts_at_step_end"] if (epd / "execution_trace.npz").exists() else None}


def rot(q):
    return Rotation.from_euler("XYZ", q[:, 3:6])


def onset(dp, dr, x, k=3):
    big = (dp > x) | (dr > x)
    for t in range(len(big) - k + 1):
        if big[t:t + k].all():
            return t
    return None


def obj_disp(ob, ref):
    p = np.linalg.norm(ob[:, :3] - ob[ref, :3], axis=1) * 1000
    r0 = Rotation.from_quat(ob[ref, [4, 5, 6, 3]])
    a = np.rad2deg((Rotation.from_quat(ob[:, [4, 5, 6, 3]]) * r0.inv()).magnitude())
    return p, a


def per_run(d):
    if d["contacts"] is not None and (d["contacts"] > 0).any():
        touch = int(np.argmax(d["contacts"] > 0))
    else:  # object moved > 2 mm / 2 deg from its settled pose (the object settles during the first ~8 steps)
        p, a = obj_disp(d["ob"], SETTLE)
        moved = ((p > 2) | (a > 2)) & (np.arange(len(p)) >= SETTLE)
        touch = int(np.argmax(moved)) if moved.any() else None
    fl = np.rad2deg(d["q"][:, FLEX].mean(1))
    if touch is None:
        return {"touch": None, "close": None, "obj_mm_at_close": None, "obj_deg_at_close": None, "lift_mm": None, "flex_max_deg": float(fl.max())}
    up = np.flatnonzero((fl >= fl[touch] + CLOSE_DEG) & (np.arange(len(fl)) >= touch))
    close = int(up[0]) if len(up) else None
    p, a = obj_disp(d["ob"], touch)  # object motion since first touch (pushing before the hand closes)
    return {"touch": touch, "close": close, "obj_mm_at_close": float(p[close]) if close is not None else None,
            "obj_deg_at_close": float(a[close]) if close is not None else None,
            "lift_mm": float((d["oa"][touch:, 2].max() - d["ob"][touch, 2]) * 1000), "flex_max_deg": float(fl.max())}


def auc(fail_vals, ok_vals):
    f, o = [x for x in fail_vals if x is not None], [x for x in ok_vals if x is not None]
    if len(f) < 3 or len(o) < 3:
        return None
    u = mannwhitneyu(f, o, alternative="two-sided")
    return {"auc_fail_higher": round(float(u.statistic / (len(f) * len(o))), 3), "p": round(float(u.pvalue), 4), "n_fail": len(f), "n_ok": len(o)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--kite", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hand", choices=list(HAND_CFG), default="barrett")
    a = ap.parse_args()
    set_hand(a.hand)
    print("hand", a.hand, "FLEX idx", FLEX, "SPREAD idx", SPREAD, flush=True)
    rows = []
    for epd in sorted(a.run.glob("ep[0-9][0-9]")):
        kd = a.kite / epd.name
        if not ((epd / "rollout_trace.npz").exists() and (kd / "rollout_trace.npz").exists()):
            continue
        D, K = load(epd), load(kd)
        n = min(len(D["q"]), len(K["q"]))
        dp = np.linalg.norm(D["q"][:n, :3] - K["q"][:n, :3], axis=1) * 1000
        dr = np.rad2deg((rot(D["q"][:n]).inv() * rot(K["q"][:n])).magnitude())
        df = np.rad2deg((D["q"][:n, FLEX] - K["q"][:n, FLEX]).mean(1))
        pr, pk = per_run(D), per_run(K)
        at = lambda arr, t: float(arr[t]) if t is not None and t < n else None  # noqa: E731
        kt = pk["touch"]
        row = {"ep": int(epd.name[2:]), "obj": D["obj"], "success": D["success"], "kite_success": K["success"],
               "onset10": onset(dp, dr, 10), "onset20": onset(dp, dr, 20),
               "touch": pr["touch"], "kite_touch": kt, "touch_delay": (pr["touch"] - kt) if pr["touch"] is not None and kt is not None else None,
               "close": pr["close"], "kite_close": pk["close"],
               "close_delay": (pr["close"] - pk["close"]) if pr["close"] is not None and pk["close"] is not None else None,
               "close_after_touch": (pr["close"] - pr["touch"]) if pr["close"] is not None and pr["touch"] is not None else None,
               "kite_close_after_touch": (pk["close"] - kt) if pk["close"] is not None and kt is not None else None,
               "d_pos_at_kite_touch": at(dp, kt), "d_rot_at_kite_touch": at(dr, kt), "d_flex_at_kite_touch": at(df, kt),
               "d_pos_at_kite_close": at(dp, pk["close"]), "d_rot_at_kite_close": at(dr, pk["close"]), "d_flex_at_kite_close": at(df, pk["close"]),
               "onset10_rel_kite_touch": (onset(dp, dr, 10) - kt) if onset(dp, dr, 10) is not None and kt is not None else None,
               "obj_mm_at_close": pr["obj_mm_at_close"], "obj_deg_at_close": pr["obj_deg_at_close"],
               "kite_obj_mm_at_close": pk["obj_mm_at_close"], "kite_obj_deg_at_close": pk["obj_deg_at_close"],
               "lift_mm": pr["lift_mm"], "kite_lift_mm": pk["lift_mm"], "flex_max_deg": pr["flex_max_deg"], "kite_flex_max_deg": pk["flex_max_deg"],
               "d_pos": dp.round(1).tolist(), "d_rot": dr.round(1).tolist(), "d_flex": df.round(1).tolist()}
        rows.append(row)
    keys = ["onset10", "onset20", "onset10_rel_kite_touch", "touch_delay", "close_delay", "close_after_touch", "d_pos_at_kite_touch",
            "d_rot_at_kite_touch", "d_flex_at_kite_touch", "d_pos_at_kite_close", "d_rot_at_kite_close", "d_flex_at_kite_close",
            "obj_mm_at_close", "obj_deg_at_close", "flex_max_deg"]

    def block(sel):
        ok, fail = [r for r in sel if r["success"]], [r for r in sel if not r["success"]]
        med = lambda rs, k: (round(float(np.median([r[k] for r in rs if r[k] is not None])), 2)  # noqa: E731
                             if any(r[k] is not None for r in rs) else None)
        return {"n": len(sel), "n_success": len(ok), "n_fail": len(fail),
                "median_success": {k: med(ok, k) for k in keys}, "median_fail": {k: med(fail, k) for k in keys},
                "auc": {k: auc([r[k] for r in fail], [r[k] for r in ok]) for k in keys},
                "never_diverged10_share": {"success": round(np.mean([r["onset10"] is None for r in ok]), 3) if ok else None,
                                           "fail": round(np.mean([r["onset10"] is None for r in fail]), 3) if fail else None}}

    kite_ref = {k: (round(float(np.median([r[f"kite_{k}"] for r in rows if r[f"kite_{k}"] is not None])), 2)
                    if any(r[f"kite_{k}"] is not None for r in rows) else None)
                for k in ("close_after_touch", "obj_mm_at_close", "obj_deg_at_close", "flex_max_deg", "lift_mm")}
    res = {"adaptation": {"hand": a.hand, "FLEX": FLEX, "SPREAD": SPREAD, "axes": HAND["axes"]}, "doc": __doc__.split("\n")[0], "n_eps": len(rows), "decoder_success": sum(r["success"] for r in rows),
           "kite_success": sum(r["kite_success"] for r in rows), "kite_reference_medians": kite_ref,
           "all": block(rows), "kite_solved": block([r for r in rows if r["kite_success"]]),
           "by_obj": {o: block([r for r in rows if r["obj"] == o]) for o in sorted({r["obj"] for r in rows})}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "divergence.json").write_text(json.dumps(res, indent=1))
    (a.out / "episodes.json").write_text(json.dumps(rows))
    print(json.dumps({k: res[k] for k in ("n_eps", "decoder_success", "kite_success", "kite_reference_medians")}, indent=1))
    for nm in ("all", "kite_solved"):
        b = res[nm]
        print(f"\n== {nm}: n {b['n']} success {b['n_success']} fail {b['n_fail']}; never diverged (10mm/10deg) {b['never_diverged10_share']}")
        for k in keys:
            print(f"  {k:26s} ok {b['median_success'][k]!s:>8s}  fail {b['median_fail'][k]!s:>8s}  {b['auc'][k]}")


if __name__ == "__main__":
    main()
