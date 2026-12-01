"""Compare regenerated episodes (same trajectory_seed) against a shipped KITE payload, array by array.

gate_compare.py <shipped.pt> <regenerated.pt> <out.json> [--seed-key trajectory_seed|source]
Episodes are matched by trajectory seed (reset payload: episode_meta.trajectory_seed; contacts payload: the
seed of its source_trajectory_index in the matching reset payload, given via --source-map shipped_src.pt regen_src.pt).
Every array in data[] is compared over the episode's rows: identical bytes, or max |diff| reported.
"""
import json, sys
import numpy as np, torch

def load(p): return torch.load(p, map_location="cpu", weights_only=False)

def slices(x):
    e = [int(v) for v in x["episode_ends"]]; s = [0] + e[:-1]
    return [slice(a, b) for a, b in zip(s, e)]

def seeds(x, src=None):
    em = x["episode_meta"]
    if "trajectory_seed" in em[0]: return [int(m["trajectory_seed"]) for m in em]
    sm = src["episode_meta"]; return [int(sm[int(m["source_trajectory_index"])]["trajectory_seed"]) for m in em]

def arr(v):
    return v.numpy() if torch.is_tensor(v) else np.asarray(v)

def main():
    a = sys.argv[1:]; ship, regen, out = load(a[0]), load(a[1]), a[2]
    srcs = (load(a[4]), load(a[5])) if len(a) > 3 and a[3] == "--source-map" else (None, None)
    s_ship, s_reg = seeds(ship, srcs[0]), seeds(regen, srcs[1])
    sl_ship, sl_reg = slices(ship), slices(regen)
    rep = {"episodes": [], "all_identical": True}
    skip_meta = {"source_pt_path", "fixed_grasp_pose_path"}
    for j, sd in enumerate(s_reg):
        i = s_ship.index(sd)
        e = {"seed": sd, "shipped_index": i, "regen_index": j, "arrays": {}, "meta_diff": {}}
        for k in sorted(ship["data"].keys()):
            if k not in regen["data"]: e["arrays"][k] = "missing in regen"; rep["all_identical"] = False; continue
            x, y = arr(ship["data"][k])[sl_ship[i]], arr(regen["data"][k])[sl_reg[j]]
            if x.shape != y.shape or x.dtype != y.dtype:
                e["arrays"][k] = f"shape/dtype {x.shape}{x.dtype} vs {y.shape}{y.dtype}"; rep["all_identical"] = False; continue
            same = x.tobytes() == y.tobytes()
            if not same:
                d = float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.dtype.kind in "fiub" else None
                e["arrays"][k] = {"identical": False, "max_abs_diff": d}; rep["all_identical"] = False
        extra = sorted(set(regen["data"]) - set(ship["data"]))
        if extra: e["extra_regen_keys"] = extra
        mi, mj = ship["episode_meta"][i], regen["episode_meta"][j]
        for k in sorted(set(mi) | set(mj)):
            if k in skip_meta: continue
            vi, vj = mi.get(k, "<absent>"), mj.get(k, "<absent>")
            if k in ("source_trajectory_index", "episode_index"): continue
            if str(np.asarray(arr(vi)).tolist()) != str(np.asarray(arr(vj)).tolist()):
                e["meta_diff"][k] = [str(vi)[:120], str(vj)[:120]]
        e["n_arrays_identical"] = sum(1 for k in ship["data"] if k not in e["arrays"])
        e["n_arrays"] = len(ship["data"])
        rep["episodes"].append(e)
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({"all_identical": rep["all_identical"], "episodes": [
        {k: e[k] for k in ("seed", "shipped_index", "n_arrays_identical", "n_arrays")} | {"diff": e["arrays"], "meta_diff": e["meta_diff"]}
        for e in rep["episodes"]]}, indent=1, default=str))

main()
