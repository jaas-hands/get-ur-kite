"""NH2 checks per new hand (docs/nh2_live_plan.md, NH's rules from newhand/stage1_report.py with NH2's 8 rows):
F1 check_f1.py pass; F2 geometry <= 2e-5 m and F3 adapter identity from <h>/bnew_tail_s0/5/j1_check.json; F4 all 40
rollouts (8 rows x shipped eps 0-4) finished with finite traces and score. Lift / success counts are information only.
    python nh2_checks_report.py <checks dir> -> <checks dir>/checks.json and prints a table"""
import json, os, sys
from pathlib import Path
import numpy as np
HANDS = tuple(os.environ.get("NH2_CHECK_HANDS", "inspire aero sharpa metahand schunk").split())  # Part C: shadow
ROWS = ("bnew_tail_s0", "bnew_tail_s1", "bnew_tail_s2", "bw1_s0", "bw1_s1", "bw1_s2", "bw1_s3", "cf3e_s0")
C = Path(sys.argv[1]); runs = C / "runs"; f1 = json.loads((C / "f1.json").read_text())
def rollout(d):
    done = d / "done"
    if not done.exists(): return {"ok": False, "why": "missing"}
    if "rc=0" not in done.read_text(): return {"ok": False, "why": done.read_text().strip()}
    sc = list(d.glob("scores_placing_*.json"))
    if not sc: return {"ok": False, "why": "no score file"}
    e = json.loads(sc[0].read_text())["episodes"][0]; ex = np.load(d / "execution_trace.npz", allow_pickle=False)
    fin = all(np.isfinite(ex[k]).all() for k in ex.files if ex[k].dtype.kind == "f" and k != "hand_object_min_dist_at_step_end") and np.isfinite(e["score"])
    if not fin: return {"ok": False, "why": "NaN / inf"}
    return {"ok": True, "lift": e["stage_done_s"].get("lift") is not None, "success": bool(e["success"])}
res = {}
for h in HANDS:
    r = {"F1": bool(f1.get(f"nh_{h}_right", {}).get("pass", False))}
    jc = runs / h / "bnew_tail_s0" / "5" / "j1_check.json"; j = json.loads(jc.read_text()) if jc.exists() else None
    r["F2_max_m"] = j["geometry"]["max_position_component_error_m"] if j else None
    r["F2"] = bool(j) and r["F2_max_m"] <= 2e-5; r["F3"] = bool(j) and bool(j["passed"])
    per = {row: [rollout(runs / h / row / str(ep)) for ep in range(5)] for row in ROWS}; allr = [x for v in per.values() for x in v]
    r["F4_finished"] = sum(x["ok"] for x in allr); r["F4"] = r["F4_finished"] == len(allr)
    r["lift_info"] = sum(x.get("lift", False) for x in allr); r["success_info"] = sum(x.get("success", False) for x in allr)
    r["problems"] = {f"{row}/{ep}": x["why"] for row, v in per.items() for ep, x in enumerate(v) if not x["ok"]}
    r["pass"] = all(r[k] for k in ("F1", "F2", "F3", "F4")); res[h] = r
(C / "checks.json").write_text(json.dumps(res, indent=1))
for h, r in res.items():
    print(f"{h:9s} F1 {r['F1']} F2 {r['F2']} ({r['F2_max_m']}) F3 {r['F3']} F4 {r['F4_finished']}/40  lift {r['lift_info']}  pass {r['pass']}  {r['problems'] or ''}")
