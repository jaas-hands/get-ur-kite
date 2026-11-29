"""Big-run Stage 1 readout (teacher ladder). Implements the decision rule fixed in scripts/decoder/primx/make_stage1.py (committed
before launch); this file is committed before any Stage 1 result exists. Each arm vs T800 (D1-bv) of the same seed, re-scored in
the same benchmark / external-hands jobs; paired bootstrap over records within seed; seeds never pooled.

    PYTHONPATH=src python scripts/decoder/primx/stage1_readout.py
Writes ${GETKITE_RUNS}/stage1_readout.json with "decision": "PICK s1_x1600" | "PICK s1_x3200" | "STOP: ...".
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from cf3f_gate import paired  # noqa: E402

R = os.environ["GETKITE_RUNS"]
SEEDS = (0, 1, 2)
EXT = ["ability", "inspire", "xhand", "schunk", "metahand", "sharpa", "aero"]
MOTIVATING = ["Wuji", "Shadow", "schunk", "sharpa", "metahand"]  # hands that motivated a prim_x axis (bigdata_proposal.md)
ANCHOR = 0.20
ARMS = ("same1600", "x1600", "x3200")


def log_eval(run, key):
    """Training-log value of `key` at the selected (best.pt) step, per seed."""
    out = []
    for s in SEEDS:
        d = Path(R) / f"{run}{'' if s == 0 else f'_s{s}'}"
        best = json.loads((d / "DONE").read_text())["best"]["step"] if (d / "DONE").exists() else None
        v = None
        for l in open(d / "log.jsonl"):
            r = json.loads(l)
            if "eval" in r and r["step"] == best:
                v = r["eval"].get(key)
        out.append(None if v is None else round(v, 4))
    return out


def main():
    M = json.load(open(f"{R}/transfer_benchmark_v1_stage1/metrics.json"))
    H = json.load(open(f"{R}/transfer_benchmark_v1_stage1_leapval105/metrics.json"))
    X = json.load(open(f"{R}/external_hands_stage1_v1/external_hands.json"))["pools"]
    pools = {"Allegro": M["val"]["allegro"], "Barrett": M["val"]["barrett"], "LEAP": M["val"]["leap"], "105": H["leap_heldout"]["leap"],
             "Wuji": M["wuji"]["wuji"], "Shadow": M["shadow"]["shadow"]}
    res = {}
    for arm in ARMS:
        sysn = f"s1{arm}"
        T = {p: [paired(F, f"{sysn}_s{s}", f"d1bv_s{s}", "corr_mm") for s in SEEDS] for p, F in pools.items()}
        hands = {p: {"diff": [round(d, 4) for d, _ in T[p]], "ci": [c for _, c in T[p]]} for p in ("Wuji", "Shadow")}
        for h in EXT:
            mc = X[h][sysn]["minus_d1bv"]["corr_mm"]
            hands[h] = {"diff": [round(x["mean_diff"], 4) for x in mc], "ci": [x["ci95"] for x in mc]}
        score = [round(sum(hands[h]["diff"][s] for h in hands) / len(hands), 4) for s in SEEDS]
        mot = [round(sum(hands[h]["diff"][s] for h in MOTIVATING) / len(MOTIVATING), 4) for s in SEEDS]
        nonmot = [round(sum(hands[h]["diff"][s] for h in hands if h not in MOTIVATING) / (len(hands) - len(MOTIVATING)), 4) for s in SEEDS]
        guard = {p: [round(d, 4) for d, _ in T[p]] for p in ("Allegro", "Barrett", "LEAP", "105")}
        eligible = not any(guard[p][s] > ANCHOR for p in guard for s in SEEDS)
        res[arm] = {"new_family_score": score, "score_motivating_hands": mot, "score_non_motivating_hands": nonmot,
                    "eligible": eligible, "source_105_diff": guard, "per_hand_corr": hands,
                    "heldout_old_bodies_mm": log_eval(f"s1_{arm}_hf", "prim_heldout:all/model/contact_mm"),
                    "heldout_primx_mm": log_eval(f"s1_{arm}_hf", "primx_heldout:all/model/contact_mm")}
    res["T800_heldout_old_bodies_mm"] = log_eval("d1_bv_long_hf", "prim_heldout:all/model/contact_mm")
    worse_than_same = {a: sum(res[a]["new_family_score"][s] > res["same1600"]["new_family_score"][s] for s in SEEDS) >= 2
                       for a in ("x1600", "x3200")}
    elig = [a for a in ("x1600", "x3200") if res[a]["eligible"]]
    if all(worse_than_same.values()):
        decision = "STOP: both prim_x arms worse than s1_same1600 on new families in >= 2/3 seeds"
    elif not elig:
        decision = "STOP: no prim_x arm eligible (source / 105 worse than T800 beyond 0.20 mm)"
    elif len(elig) == 1:
        decision = f"PICK s1_{elig[0]}"
    else:
        x16_lower = sum(res["x1600"]["new_family_score"][s] < res["x3200"]["new_family_score"][s] for s in SEEDS) >= 2
        decision = "PICK s1_x1600" if x16_lower else "PICK s1_x3200"
    out = {"decision": decision, "worse_than_same1600": worse_than_same, "arms": res}
    json.dump(out, open(f"{R}/stage1_readout.json", "w"), indent=1)
    print(f"STAGE 1 DECISION: {decision}")
    for a in ARMS:
        r = res[a]
        print(f"  s1_{a:9s} new-family score vs T800 {r['new_family_score']} (motivating {r['score_motivating_hands']}, "
              f"non-motivating {r['score_non_motivating_hands']}); eligible {r['eligible']}; held-out primx {r['heldout_primx_mm']}; "
              f"held-out old bodies {r['heldout_old_bodies_mm']} (T800 {res['T800_heldout_old_bodies_mm']})")


if __name__ == "__main__":
    main()
