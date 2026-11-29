"""CF-3h tail fine-tune readout (docs/cf3h_tail_finetune.md, predeclared 2026-11-29 before any training). The tail arm
(cf3htail) vs frozen CF-3e of the same seed (it is initialised from it); the control arm (cf3hctrl) is scored the same way and
reported. Paired over the same records within seed; seeds never pooled. Pass = all of:
  * Q1, Q3, Q4, Q5 as every CF-3f arm (cf3f_gate.readout); Q2 as non-inferiority (105 held-out LEAP, near-goal starts:
    corr_mm not significantly higher than CF-3e in any seed AND arm - CF-3e <= +0.20 mm in every seed; the numeric margin
    added 2026-11-29 before any result, at Anushka's suggestion);
  * W1: starts at 3x KITE noise, 105 pool: corr_mm lower than CF-3e in 3/3 seeds, significantly lower in >= 2/3, higher in none;
  * W2: starts at 3x KITE noise: Wuji and Shadow corr_mm not significantly higher than CF-3e in any seed;
  * S1 (gain): step-saturation check on Barrett validation: median along/d0 over examples with 15 <= d0 < 30 mm higher than
    CF-3e in 3/3 seeds (paired bootstrap CI above 0 in >= 2/3) AND higher than the control arm in 3/3 seeds;
  * S2 (cap): median wrist step over examples with d0 >= 45 mm higher than CF-3e in 3/3 seeds (CI above 0 in >= 2/3).
Reported, not gating: the control arm on every row; near-goal along/d0 (d0 < 10 mm); Wuji / LEAP 105 step tables; external
hands; keep-up (along/d0 at 30-45 mm vs ~0.6) and no-runaway (wrist step not shrinking from the 30-45 to the
100-150 mm bin) on every pool and system; the best-on-source-val step of each run (from log.jsonl; the final checkpoint is the one scored); the repeated-call
check (multicall_check.py: 8 calls from 1x / 3x starts, overshoot and drift); Janice's episode 55 (delivery additionally needs
the grasp to succeed there, judged separately).

    PYTHONPATH=src python scripts/decoder/benchmark/cf3h_gate.py
Needs transfer_benchmark_v1_cf3h{,_leapval105}{,_wide3x}/metrics.json and step_saturation_cf3h/per_example.pt under
$GETKITE_RUNS. Writes ${GETKITE_RUNS}/cf3h_gate.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf3f_gate import R, REF, SEEDS, prim_heldout, readout  # noqa: E402

N_BOOT = 2000


def boot_median_diff(a, b, rng):
    """paired: median(a) - median(b) over the same examples, 95 % percentile CI."""
    n = len(a)
    d = float(np.median(a) - np.median(b))
    reps = [np.median(a[i]) - np.median(b[i]) for i in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    return round(d, 4), [round(float(x), 4) for x in np.quantile(reps, [0.025, 0.975])]


def step_rows(PE, pool, arm, ref, rng):
    out = {"gain_15_30": [], "cap_45plus": [], "gain_0_10": []}
    for s in SEEDS:
        A, B = PE[pool][f"{arm}_s{s}"], PE[pool][f"{ref}_s{s}"]
        d0 = B["d0_mm"].numpy()
        assert np.allclose(d0, A["d0_mm"].numpy())  # same records and starts
        ratio = lambda X: X["along_mm"].numpy() / np.maximum(d0, 1e-6)  # noqa: E731
        for k, sel, f in (("gain_15_30", (d0 >= 15) & (d0 < 30), ratio), ("gain_0_10", d0 < 10, ratio),
                          ("cap_45plus", d0 >= 45, lambda X: X["step_mm"].numpy())):
            out[k].append(boot_median_diff(f(A)[sel], f(B)[sel], rng))
    return out


def best_val_steps(run):
    """per seed: the step with the best source-validation key (success, then -contact_mm), from log.jsonl; reference only."""
    out = []
    for sfx in ("", "_s1", "_s2"):
        best = None
        for line in open(f"{R}/{run}{sfx}/log.jsonl"):
            r = json.loads(line)
            if "eval" in r:
                k = (r["eval"]["all/model/success"], -r["eval"]["all/model/contact_mm"])
                if best is None or k > best[0]:
                    best = (k, r["step"])
        out.append(best[1] if best else None)
    return out


RUNAWAY_BINS = [(30, 45), (45, 70), (70, 100), (100, 150)]
RUNAWAY_TOL_MM = 0.5


def keepup_runaway(PE, pool):
    """Reported, not gating (added 2026-11-29 before any result, after Anushka's reading of Janice's ep55 traces).
    keep-up: median along/d0 over 30 <= d0 < 45 mm, against ~0.6 needed to hold a steady lag at ~24 mm per step at a 40 mm lag.
    no-runaway: median wrist step per d0 bin (30-45, 45-70, 70-100, 100-150 mm) never drops by more than RUNAWAY_TOL_MM from one
    bin to the next. Every system in the step-saturation run (both arms, CF-3e, KITE where it has a head)."""
    out = {}
    for n, X in PE[pool].items():
        d0 = X["d0_mm"].numpy()
        sel = (d0 >= 30) & (d0 < 45)
        keep = float(np.median(X["along_mm"].numpy()[sel] / d0[sel])) if sel.any() else None
        steps = [float(np.median(X["step_mm"].numpy()[(d0 >= lo) & (d0 < hi)])) if ((d0 >= lo) & (d0 < hi)).any() else None
                 for lo, hi in RUNAWAY_BINS]
        ok = all(b >= a - RUNAWAY_TOL_MM for a, b in zip(steps, steps[1:]) if a is not None and b is not None)
        out[n] = {"keepup_along_over_d0_30_45": None if keep is None else round(keep, 3), "keepup_ge_0.6": keep is not None and keep >= 0.6,
                  "step_median_by_bin": [None if x is None else round(x, 2) for x in steps], "no_runaway": ok}
    return out


def passes(rows):  # 3/3 above 0, CI above 0 in >= 2/3
    return sum(d > 0 for d, _ in rows) == 3 and sum(ci[0] > 0 for _, ci in rows) >= 2


def main():
    rng = np.random.default_rng(0)
    L = lambda n: json.load(open(f"{R}/transfer_benchmark_v1_{n}/metrics.json"))  # noqa: E731
    M, H, Mw, Hw = L("cf3h"), L("cf3h_leapval105"), L("cf3h_wide3x"), L("cf3h_leapval105_wide3x")
    PE = torch.load(f"{R}/step_saturation_cf3h/per_example.pt", weights_only=False)
    G = {}
    for arm in ("tail", "ctrl"):
        sysname = f"cf3h{arm}"
        prim = (prim_heldout(f"cf3h_{arm}_hf"), prim_heldout("cf3e_long_hf"))
        o, _, _ = readout(M, H, None, sysname, REF, prim)
        h = o[f"vs_{REF}"]["held-out LEAP (105)"]["corr_mm"]
        o["Q2"] = all(v >= 0 for v in h["verdict"]) and all(d <= 0.20 for d in h["diff"])  # non-inferiority, margin +0.20 mm
        wo, _, _ = readout(Mw, Hw, None, sysname, REF)
        Cw = wo[f"vs_{REF}"]
        hw = Cw["held-out LEAP (105)"]["corr_mm"]
        o["W1"] = sum(d < 0 for d in hw["diff"]) == 3 and sum(v > 0 for v in hw["verdict"]) >= 2 and all(v >= 0 for v in hw["verdict"])
        o["W2"] = all(v >= 0 for p in ("Wuji", "Shadow") for v in Cw[p]["corr_mm"]["verdict"])
        o["wide3x"] = Cw
        st = step_rows(PE, "barrett_val", sysname, REF, rng)
        o["step_vs_cf3e"] = st
        o["S1_vs_cf3e"], o["S2"] = passes(st["gain_15_30"]), passes(st["cap_45plus"])
        o["step_other_pools"] = {p: step_rows(PE, p, sysname, REF, rng) for p in ("leap_heldout_105", "wuji") if p in PE}
        o["best_val_step"] = best_val_steps(f"cf3h_{arm}_hf")  # reference only (the final checkpoint is scored)
        G[arm] = o
    ctl = step_rows(PE, "barrett_val", "cf3htail", "cf3hctrl", rng)["gain_15_30"]
    G["tail"]["step_vs_ctrl_gain_15_30"] = ctl
    G["tail"]["S1"] = G["tail"]["S1_vs_cf3e"] and sum(d > 0 for d, _ in ctl) == 3
    t = G["tail"]
    t["pass"] = all(t[k] for k in ("Q1", "Q2", "Q3", "Q4", "Q5", "W1", "W2", "S1", "S2"))
    G["keepup_runaway"] = {p: keepup_runaway(PE, p) for p in ("barrett_val", "leap_heldout_105", "wuji") if p in PE}  # reported
    json.dump(G, open(f"{R}/cf3h_gate.json", "w"), indent=1)
    for arm in ("tail", "ctrl"):
        o = G[arm]
        print(arm, json.dumps({k: o.get(k) for k in ("Q1", "Q2", "Q3", "Q4", "Q5", "W1", "W2", "S1_vs_cf3e", "S1", "S2", "pass")}))
        print("  prim_heldout", o.get("prim_heldout_mm"), "best-val step (reference):", o["best_val_step"])
        for n, x in o[f"vs_{REF}"].items():
            print(f"  near-goal {n:22s} corr {x['corr_mm']['diff']} {x['corr_mm']['verdict']}")
        for n, x in o["wide3x"].items():
            print(f"  wide3x    {n:22s} corr {x['corr_mm']['diff']} {x['corr_mm']['verdict']}")
        print("  Barrett step vs CF-3e:", json.dumps(o["step_vs_cf3e"]))
    print("tail vs ctrl, gain 15-30:", ctl)
    for p, rows in G["keepup_runaway"].items():  # reported, not gating
        for n, r in rows.items():
            print(f"  keep-up / no-runaway {p:16s} {n:14s} along/d0 30-45 {r['keepup_along_over_d0_30_45']} "
                  f"(>=0.6: {r['keepup_ge_0.6']}); step by bin {r['step_median_by_bin']} no_runaway {r['no_runaway']}")
    print("PASS" if t["pass"] else "FAIL", "(tail arm; delivery also needs episode 55)")


if __name__ == "__main__":
    main()
