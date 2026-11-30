"""CF-3i arm (A) cf3i_taillo readout (docs/cf3i_proposal.md, predeclared 2026-11-29 before launch). Arm vs frozen CF-3e of the
same seed, paired over the same records, seeds never pooled. Pass = all of:
  * N1: near-goal corr_mm after 3 calls (nearcall_benchmark.py) on Allegro / Barrett / LEAP val, 105, Wuji, Shadow:
        arm - CF-3e paired-bootstrap 95 % CI upper <= +0.20 mm, every pool and seed;
  * N2: single-call near-goal corr_mm (transfer benchmark) on the same pools: CI upper <= +0.50 mm, every pool and seed;
  * N3: held-out generated bodies (training log, final step): arm - CF-3e <= +0.10 mm in every seed;
  * W1 / W2 as CF-3h: 3x starts, 105 corr_mm lower in 3/3 (significantly in >= 2/3, higher in none); Wuji and Shadow not
        significantly higher in any seed;
  * S1: Barrett val gain (along/d0, 15 <= d0 < 30 mm) above CF-3e in 3/3 seeds (CI above 0 in >= 2/3) and above the CF-3h ctrl
        arm in 3/3; S2: cap (median step, d0 >= 45 mm) above CF-3e in 3/3 (CI above 0 in >= 2/3);
  * T1: single-call near-goal corr_mm cost vs CF-3e on Wuji and on Shadow lower than the CF-3h tail arm's, in 3/3 seeds each.
Reported, not gating: the CF-3h tail and ctrl rows; keep-up / no-runaway; the ep55 replay; multicall; external hands.

    PYTHONPATH=src python scripts/decoder/benchmark/cf3i_gate.py
Needs under $GETKITE_RUNS: transfer_benchmark_v1_cf3i{,_leapval105}{,_wide3x}/metrics.json, nearcall_cf3i/nearcall.json,
step_saturation_cf3i/per_example.pt, and the cf3i_taillo_hf* / cf3e_long_hf* training logs. Writes cf3i_gate.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf3f_gate import R, REF, SEEDS, prim_heldout, readout  # noqa: E402
from cf3h_gate import keepup_runaway, passes, step_rows  # noqa: E402

ARMS = {"taillo": ("cf3itaillo", "cf3i_taillo_hf", ""), "tailteach": ("cf3itailteach", "cf3i_tailteach_hf", "b"),
        "combo": ("cf3icombo", "cf3i_combo_hf", "c")}
ARM, RUN, TAG = ARMS[sys.argv[1] if len(sys.argv) > 1 else "taillo"]  # (B): python cf3i_gate.py tailteach
GATE_POOLS = {"Allegro": "allegro", "Barrett": "barrett", "LEAP": "leap", "held-out LEAP (105)": "leap_heldout_105",
              "Wuji": "wuji", "Shadow": "shadow"}
N1_MARGIN, N2_MARGIN, N3_MARGIN = 0.20, 0.50, 0.10


def main():
    rng = np.random.default_rng(0)
    L = lambda n: json.load(open(f"{R}/transfer_benchmark_v1_{n}/metrics.json"))  # noqa: E731
    M, H, Mw, Hw = L(f"cf3i{TAG}"), L(f"cf3i{TAG}_leapval105"), L(f"cf3i{TAG}_wide3x"), L(f"cf3i{TAG}_leapval105_wide3x")
    NC = json.load(open(f"{R}/nearcall_cf3i{TAG}/nearcall.json"))
    PE = torch.load(f"{R}/step_saturation_cf3i{TAG}/per_example.pt", weights_only=False)
    G = {}
    out, _, _ = readout(M, H, None, ARM, REF)
    C = out[f"vs_{REF}"]
    # N1: after 3 calls
    n1 = {}
    for nm, key in GATE_POOLS.items():
        rows = NC[key]["paired_vs_ref"]
        n1[nm] = [{"diff": rows[f"{ARM}_s{s}"][-1]["mean_diff"], "ci": rows[f"{ARM}_s{s}"][-1]["ci95"]} for s in SEEDS]
    G["N1_3call"] = n1
    G["N1"] = all(r["ci"][1] <= N1_MARGIN for v in n1.values() for r in v)
    # N2: single-call guard
    n2 = {nm: {"diff": C[nm]["corr_mm"]["diff"], "ci": C[nm]["corr_mm"]["ci"]} for nm in GATE_POOLS}
    G["N2_single_call"] = n2
    G["N2"] = all(ci[1] <= N2_MARGIN for v in n2.values() for ci in v["ci"])
    # N3: held-out generated bodies, training log at the final step
    a, b = prim_heldout(RUN), prim_heldout("cf3e_long_hf")
    G["N3_prim_heldout_mm"] = {"arm": [round(x, 3) for x in a], REF: [round(x, 3) for x in b], "diff": [round(x - y, 3) for x, y in zip(a, b)]}
    G["N3"] = all(x - y <= N3_MARGIN for x, y in zip(a, b))
    # W1 / W2: 3x starts
    wo, _, _ = readout(Mw, Hw, None, ARM, REF)
    Cw = wo[f"vs_{REF}"]
    hw = Cw["held-out LEAP (105)"]["corr_mm"]
    G["W1"] = sum(d < 0 for d in hw["diff"]) == 3 and sum(v > 0 for v in hw["verdict"]) >= 2 and all(v >= 0 for v in hw["verdict"])
    G["W2"] = all(v >= 0 for p in ("Wuji", "Shadow") for v in Cw[p]["corr_mm"]["verdict"])
    G["wide3x"] = {p: Cw[p]["corr_mm"] for p in Cw}
    # S1 / S2: step size (Barrett val)
    st = step_rows(PE, "barrett_val", ARM, REF, rng)
    vs_ctrl = step_rows(PE, "barrett_val", ARM, "cf3hctrl", rng)["gain_15_30"]
    G["step_vs_cf3e"], G["step_vs_cf3hctrl_gain_15_30"] = st, vs_ctrl
    G["S1"] = passes(st["gain_15_30"]) and sum(d > 0 for d, _ in vs_ctrl) == 3
    G["S2"] = passes(st["cap_45plus"])
    # T1: new-family single-call cost below the CF-3h tail's, same run
    th, _, _ = readout(M, H, None, "cf3htail", REF)
    Ct = th[f"vs_{REF}"]
    G["T1_rows"] = {p: {ARM: C[p]["corr_mm"]["diff"], "cf3htail": Ct[p]["corr_mm"]["diff"]} for p in ("Wuji", "Shadow")}
    G["T1"] = all(a_ < b_ for p in ("Wuji", "Shadow") for a_, b_ in zip(C[p]["corr_mm"]["diff"], Ct[p]["corr_mm"]["diff"]))
    G["pass"] = all(G[k] for k in ("N1", "N2", "N3", "W1", "W2", "S1", "S2", "T1"))
    # reported
    G["reported"] = {"vs_cf3e_single_call_all_pools": C, "cf3htail_vs_cf3e": Ct,
                     "keepup_runaway": {p: keepup_runaway(PE, p) for p in ("barrett_val", "leap_heldout_105", "wuji") if p in PE},
                     "N1_3call_cf3htail": {nm: [NC[key]["paired_vs_ref"].get(f"cf3htail_s{s}", [{}])[-1] for s in SEEDS]
                                            for nm, key in GATE_POOLS.items()}}
    json.dump(G, open(f"{R}/cf3i{TAG}_gate.json", "w"), indent=1)
    print(json.dumps({k: G[k] for k in ("N1", "N2", "N3", "W1", "W2", "S1", "S2", "T1", "pass")}))
    for nm in GATE_POOLS:
        print(f"  {nm:22s} 3-call {[r['diff'] for r in n1[nm]]} ci-up {[r['ci'][1] for r in n1[nm]]}   "
              f"1-call {n2[nm]['diff']} ci-up {[c[1] for c in n2[nm]['ci']]}")
    print("  N3 prim_heldout", G["N3_prim_heldout_mm"])
    print("  T1", G["T1_rows"])
    print("  S1/S2", json.dumps(st), "vs ctrl", vs_ctrl)
    print("PASS" if G["pass"] else "FAIL", "(delivery also needs ep55 in a simulator run)")


if __name__ == "__main__":
    main()
