"""NH stage 1 per-hand verdict (docs/newhand_live_proposal.md + Amendment log), from a stage-1 box's outputs.

    python stage1_report.py <runs dir> <f1.json> <out.md> [<f0_compare.json>]

Per hand (any failure = dropped from stage 2; nothing is tuned to pass):
  F1  check_f1.py "pass" for nh_<h>_right.
  F2  <h>/bnew_tail_s0/5/j1_check.json geometry: max position component error <= 2e-5 m (8 random poses).
  F3  the same j1_check.json "passed" (t <= 1e-5 m, R <= 1e-4, qc <= 1e-4; couplings <= 1e-6).
  F4  the 7 rows x shipped eps 0-4 (35 rollouts): every one finished (done rc=0, score file, no NaN in the executed trace)
      AND (entry rule, Aryan 2026-12-01) at least one of the 35 reached the LIFT stage (score stage_done_s.lift set).
      Success counts are listed as information only.
F0 is global (f0_compare.json: Barrett ep55 / Wuji / Allegro eps 0-2 before vs after the patch).
Stage 2b: NH_STAGE1_HANDS=leap_i0m2r0t4g3,leap_i4m2r4t4g2,leap_i0m4r3t2g4 (same checks and entry rule; default = the 7 hands)."""
import json, os, sys
from pathlib import Path
import numpy as np

HANDS = ("ability", "inspire", "xhand", "schunk", "metahand", "sharpa", "aero")
if os.environ.get("NH_STAGE1_HANDS"):
    HANDS = tuple(os.environ["NH_STAGE1_HANDS"].split(","))
ROWS = ("bnew_tail_s0", "bnew_tail_s0_wrist15", "bw1_s2_100k_raw", "bw1_s3_100k_raw", "bw1pf_s2", "bw1pf_s3", "cf3e_s0")
runs, f1p, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
f1 = json.loads(f1p.read_text()) if f1p.exists() else {}
f0 = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else None


def rollout(d):
    done = d / "done"
    if not done.exists():
        return {"ok": False, "why": "missing"}
    if "rc=0" not in done.read_text():
        return {"ok": False, "why": done.read_text().strip()}
    sc = list(d.glob("scores_placing_*.json"))
    if not sc:
        return {"ok": False, "why": "no score file"}
    e = json.loads(sc[0].read_text())["episodes"][0]
    ex = np.load(d / "execution_trace.npz", allow_pickle=False)
    finite = all(np.isfinite(ex[k]).all() for k in ex.files if ex[k].dtype.kind == "f" and k != "hand_object_min_dist_at_step_end") and np.isfinite(e["score"])  # Aryan 2026-12-02 "A": KITE's NaN-by-design field excluded by name
    if not finite:
        return {"ok": False, "why": "NaN / inf"}
    return {"ok": True, "lift": e["stage_done_s"].get("lift") is not None, "success": bool(e["success"]), "steps": e["steps"]}


res = {}
for h in HANDS:
    k = f"nh_{h}_right"; r = {}
    r["F1"] = bool(f1.get(k, {}).get("pass", False))
    jc = runs / h / "bnew_tail_s0" / "5" / "j1_check.json"
    j = json.loads(jc.read_text()) if jc.exists() else None
    r["F2_max_m"] = j["geometry"]["max_position_component_error_m"] if j else None
    r["F2"] = bool(j) and r["F2_max_m"] <= 2e-5
    r["F3"] = bool(j) and bool(j["passed"])
    r["F3_errors"] = j["benchmark_J1_inference_max_errors"] if j else None
    per = {row: [rollout(runs / h / row / str(ep)) for ep in range(5)] for row in ROWS}
    allr = [x for v in per.values() for x in v]
    r["F4_finished"] = sum(x["ok"] for x in allr); r["F4_lift"] = sum(x.get("lift", False) for x in allr)
    r["F4_success_info"] = sum(x.get("success", False) for x in allr)
    r["F4_lift_by_row"] = {row: sum(x.get("lift", False) for x in v) for row, v in per.items()}
    r["F4_problems"] = {f"{row}/{ep}": x["why"] for row, v in per.items() for ep, x in enumerate(v) if not x["ok"]}
    r["F4"] = r["F4_finished"] == 35 and r["F4_lift"] >= 1
    r["stage2"] = all(r[c] for c in ("F1", "F2", "F3", "F4"))
    res[h] = r

L = ["# NH stage 1 per-hand results", ""]
if f0 is not None:
    L += [f"F0 (global): {'PASS' if not f0['different'] else 'FAIL'} - {len(f0['runs'])} runs before vs after the patch; "
          f"traces / actions / results / lag byte-identical, scores equal except paths and decoder timing.", ""]
L += ["| hand | F1 | F2 max (m) | F3 | F4 finished / 35 | F4 lift / 35 | success (info) | stage 2 |", "|---|---|---|---|---|---|---|---|"]
yn = lambda b: "pass" if b else "FAIL"  # noqa: E731
for h, r in res.items():
    f2 = f"{r['F2_max_m']:.1e}" if r["F2_max_m"] is not None else "-"
    L.append(f"| {h} | {yn(r['F1'])} | {f2} ({yn(r['F2'])}) | {yn(r['F3'])} | {r['F4_finished']} | {r['F4_lift']} | "
             f"{r['F4_success_info']} | {'ENTERS' if r['stage2'] else 'dropped'} |")
L += ["", "LIFT by row (of 5): " + "; ".join(f"{h}: " + ", ".join(f"{k} {v}" for k, v in r["F4_lift_by_row"].items()) for h, r in res.items())]
probs = {h: r["F4_problems"] for h, r in res.items() if r["F4_problems"]}
if probs:
    L += ["", "F4 rollouts that did not finish: " + json.dumps(probs)]
outp.write_text("\n".join(L) + "\n"); outp.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
print("\n".join(L))
