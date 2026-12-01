"""Thin wrapper around the COMMITTED scripts/decoder/benchmark/cf3f_gate.py (imported unchanged) for the widestart entry on
Anushka's CF-3S wide seeds 0-2 (aliased as cf3f_widestart_hf_s3..s5 by run_widestart_eval_cf3s.sh). Same readout(), same Q1-Q5
and W1/W2 code; the only difference from cf3f_gate.py's main() for "widestart": if the arm's training log (DONE / log.jsonl) is
missing, Q4 is reported as not computable (prim = None, so readout() leaves Q4 out and its "pass" is False by construction);
"pass_determinable" says whether the gate could be decided. Writes ${GETKITE_RUNS}/cf3s_wide_gate.json.
"""
import importlib.util
import json
import os
from pathlib import Path

spec = importlib.util.spec_from_file_location("cf3f_gate", Path(__file__).resolve().parents[1] / "cf3f_gate.py")
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
R, REF, sysname = G.R, G.REF, "cf3fwidestart"

M = json.load(open(f"{R}/transfer_benchmark_v1_{sysname}/metrics.json"))
H = json.load(open(f"{R}/transfer_benchmark_v1_{sysname}_leapval105/metrics.json"))
note = {}
try:
    prim = (G.prim_heldout("cf3f_widestart_hf", ("_s3", "_s4", "_s5")), G.prim_heldout("cf3e_long_hf"))
except FileNotFoundError as e:
    prim = None
    note["Q4"] = f"not computable: {e.filename} missing (the arm upload has best.pt + config.json only)"
    try:
        note["cf3e_prim_heldout_mm"] = [round(x, 3) for x in G.prim_heldout("cf3e_long_hf")]
    except Exception as e2:  # reported only
        note["cf3e_prim_heldout_mm"] = f"error {e2}"
out, pools, refs = G.readout(M, H, None, sysname, REF, prim)
# W: verbatim logic of cf3f_gate.py main() (widestart branch)
Mw = json.load(open(f"{R}/transfer_benchmark_v1_{sysname}_wide3x/metrics.json"))
Hw = json.load(open(f"{R}/transfer_benchmark_v1_{sysname}_leapval105_wide3x/metrics.json"))
wo, _, _ = G.readout(Mw, Hw, None, sysname, REF)
Cw = wo[f"vs_{REF}"]
hw = Cw["held-out LEAP (105)"]["corr_mm"]
W1 = sum(d < 0 for d in hw["diff"]) == 3 and sum(v > 0 for v in hw["verdict"]) >= 2 and all(v >= 0 for v in hw["verdict"])
W2 = all(v >= 0 for p in ("Wuji", "Shadow") for v in Cw[p]["corr_mm"]["verdict"])
out["wide3x"] = {"vs_cf3e": Cw, "W1_105_better": W1, "W2_new_families_not_worse": W2}
out["W"] = W1 and W2
out["pass"] = out["pass"] and out["W"]
out["pass_determinable"] = prim is not None
out["notes"] = note
out["arm"] = "Anushka CF-3S wide seeds 0-2 (runs/cf3s_wide_hf, _s1, _s2) paired with CF-3e seeds 0-2"
print("wide3x:", json.dumps({"W1": W1, "W2": W2, "W": out["W"]}))
for n in Cw:
    print(f"  wide3x {n:22s} corr {Cw[n]['corr_mm']['diff']} {Cw[n]['corr_mm']['verdict']}")
json.dump(out, open(f"{R}/cf3s_wide_gate.json", "w"), indent=1)
G.show(out, pools, refs, sysname)
print("pass_determinable:", out["pass_determinable"], json.dumps(note))
