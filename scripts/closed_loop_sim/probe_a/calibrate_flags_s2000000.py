import json, sys, glob, numpy as np, torch
from scipy.spatial.transform import Rotation
S = sys.argv[1]; ph_cache = {}
def phases(rt):
    p = str(rt["contact_source_pt_path"]); ep = int(rt["contact_episode_indices"][0])
    if p not in ph_cache: ph_cache[p] = torch.load(p, map_location="cpu", weights_only=False)
    src = ph_cache[p]; ends = src["episode_ends"]; sl = slice(int(ends[ep-1]) if ep else 0, int(ends[ep]))
    return src["data"]["phase"][sl].numpy().astype(int)
def one(d):
    rt = np.load(d + "/rollout_trace.npz", allow_pickle=True); ex = np.load(d + "/execution_trace.npz")
    sc = json.load(open(glob.glob(d + "/scores_placing_*.json")[0]))["episodes"][0]
    ob = rt["object_pose_before"].astype(np.float64); c = ex["object_contacts_at_step_end"] > 0
    ph = phases(rt)[:len(ob)]; close_end = int(np.flatnonzero(ph == 2)[-1]); lift0 = close_end + 1
    dt = float(rt["dt"]); lift_t = sc["stage_done_s"].get("lift"); lift_step = int(round(lift_t / dt)) if lift_t is not None else len(ob)
    R = Rotation.from_quat(ob[:, [4, 5, 6, 3]]); z = R.apply([0, 0, 1]); z0 = z[8]
    tilt = np.degrees(np.arccos(np.clip(z @ z0, -1, 1)))
    out = {"tilt_before_lift": float(tilt[8:close_end + 1].max()), "tilt_to_liftdone": float(tilt[8:max(9, lift_step)].max()), "close_end": close_end, "lift_step": lift_step, "first_phase2": int(np.flatnonzero(ph == 2)[0])}
    if c.any():
        t = int(np.argmax(c)); k = max(t, close_end)
        out["disp_touch_to_closeend"] = float(np.linalg.norm(ob[k, :3] - ob[t, :3]) * 1000)
        out["touch"] = t
    return out
for h in ("barrett", "wuji"):
    for s in ("kite", "bnew_tail_s0", "cf3e_long_hf"):
        rows = [one(d) for d in sorted(glob.glob(f"{S}/fresh/runs/{h}/{s}/*"))]
        D = np.array([r["disp_touch_to_closeend"] for r in rows if "disp_touch_to_closeend" in r]); T = np.array([r["tilt_before_lift"] for r in rows])
        print(h, s, "disp touch->end of closing phase mm p50/90/95:", np.round(np.percentile(D, [50, 90, 95]), 1), ">30:", round((D > 30).mean(), 2),
              "| tilt before lift p50/90/95:", np.round(np.percentile(T, [50, 90, 95]), 1), ">30:", round((T > 30).mean(), 2),
              "| touch median", np.median([r["touch"] for r in rows if "touch" in r]), "close_end", rows[0]["close_end"], "first p2", rows[0]["first_phase2"])
