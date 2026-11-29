"""Big-run Stage 2 gate. Implements the gate fixed in scripts/decoder/primx/make_stage2.py (committed before launch); this file is
committed before any Stage-2 result exists. Per arm, per seed, arm - CF-3e of the same seed, re-scored in the same benchmark /
external-hands jobs; paired bootstrap within seed; seeds never pooled.

    PYTHONPATH=src python scripts/decoder/primx/stage2_gate.py PICK ARM [CKPT_TAG]   # PICK x1600|x3200, ARM snew|bnew
Writes ${GETKITE_RUNS}/stage2_{ARM}_{PICK}_gate.json. B-new is also compared with big (reported).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from cf3f_gate import paired, prim_heldout  # noqa: E402

R = os.environ["GETKITE_RUNS"]
SEEDS = (0, 1, 2)
EXT = ["ability", "inspire", "xhand", "schunk", "metahand", "sharpa", "aero"]
MOTIVATING = ["Wuji", "Shadow", "schunk", "sharpa", "metahand"]
A_SRC, A_105, A_WUJI, A_SHADOW, A_BODIES = 0.20, 0.20, 0.54, 0.82, 0.14


def heldout_primx(run):
    out = []
    for s in SEEDS:
        d = Path(R) / f"{run}{'' if s == 0 else f'_s{s}'}"
        best = json.loads((d / "DONE").read_text())["best"]["step"]
        v = [r["eval"].get("primx_heldout:all/model/contact_mm") for r in map(json.loads, open(d / "log.jsonl"))
             if "eval" in r and r["step"] == best]
        out.append(round(v[-1], 4) if v and v[-1] is not None else None)
    return out


def rows(M, H, X, sysn, ref):
    pools = {"Allegro": M["val"]["allegro"], "Barrett": M["val"]["barrett"], "LEAP": M["val"]["leap"],
             "105": H["leap_heldout"]["leap"], "Wuji": M["wuji"]["wuji"], "Shadow": M["shadow"]["shadow"]}
    T = {p: [paired(F, f"{sysn}_s{s}", f"{ref}_s{s}", "corr_mm") for s in SEEDS] for p, F in pools.items()}
    W = {p: [round(paired(F, f"{sysn}_s{s}", f"{ref}_s{s}", "wrist_mm")[0], 4) for s in SEEDS] for p, F in pools.items()}
    hands = {p: {"diff": [round(d, 4) for d, _ in T[p]], "ci": [c for _, c in T[p]]} for p in ("Wuji", "Shadow")}
    for h in EXT:
        mc = X[h][sysn][f"minus_{ref}"]["corr_mm"]
        hands[h] = {"diff": [round(x["mean_diff"], 4) for x in mc], "ci": [x["ci95"] for x in mc]}
    return T, W, hands


def main():
    pick, arm = sys.argv[1], sys.argv[2]
    sysn = f"s2{arm}{pick}"
    M = json.load(open(f"{R}/transfer_benchmark_v1_stage2_{pick}/metrics.json"))
    H = json.load(open(f"{R}/transfer_benchmark_v1_stage2_{pick}_leapval105/metrics.json"))
    X = json.load(open(f"{R}/external_hands_stage2_{pick}_v1/external_hands.json"))["pools"]
    T, W, hands = rows(M, H, X, sysn, "cf3e")
    src = {p: [round(d, 4) for d, _ in T[p]] for p in ("Allegro", "Barrett", "LEAP")}
    q1 = not any(v > A_SRC for p in src for v in src[p])
    p105 = [round(d, 4) for d, _ in T["105"]]
    q2 = not any(v > A_105 for v in p105)
    score = [round(sum(hands[h]["diff"][s] for h in hands) / len(hands), 4) for s in SEEDS]
    better = [sum(hands[h]["ci"][s][1] < 0 for h in hands) for s in SEEDS]
    guard = any(hands["Wuji"]["diff"][s] > A_WUJI or hands["Shadow"]["diff"][s] > A_SHADOW for s in SEEDS)
    q3 = sum(x < 0 for x in score) >= 2 and sum(b >= 5 for b in better) >= 2 and not guard
    run = f"s2_{arm}_{pick}_hf"
    pb = [round(a - b, 3) for a, b in zip(prim_heldout(run), prim_heldout("cf3e_long_hf"))]
    q4 = not any(x > A_BODIES for x in pb)
    mot = [round(sum(hands[h]["diff"][s] for h in MOTIVATING) / len(MOTIVATING), 4) for s in SEEDS]
    nonmot = [round(sum(hands[h]["diff"][s] for h in hands if h not in MOTIVATING) / (len(hands) - len(MOTIVATING)), 4) for s in SEEDS]
    out = {"pick": pick, "arm": arm, "PASS": q1 and q2 and q3 and q4, "Q1_source": q1, "Q2_105": q2, "Q3_new_families": q3,
           "Q4_heldout_bodies": q4, "source_diff": src, "105_diff": p105, "new_family_score": score, "hands_sig_better": better,
           "wuji_shadow_guard_violated": guard, "heldout_bodies_diff": pb, "score_motivating": mot, "score_non_motivating": nonmot,
           "per_hand_corr": hands, "wrist_diff": W, "heldout_primx_mm": heldout_primx(run)}
    if arm == "bnew":
        Tb, _, hb = rows(M, H, X, sysn, "cf3fbig")
        out["vs_big"] = {"new_family_score": [round(sum(hb[h]["diff"][s] for h in hb) / len(hb), 4) for s in SEEDS],
                         "source_105": {p: [round(d, 4) for d, _ in Tb[p]] for p in ("Allegro", "Barrett", "LEAP", "105")}}
    json.dump(out, open(f"{R}/stage2_{arm}_{pick}_gate.json", "w"), indent=1)
    print(f"STAGE 2 {arm} ({pick}): PASS={out['PASS']}  Q1 {q1}  Q2 {q2}  Q3 {q3}  Q4 {q4}")
    print(f"  new-family score vs CF-3e {score} (motivating {mot}, non-motivating {nonmot}); sig better {better}")
    print(f"  source {src}; 105 {p105}; held-out bodies {pb}; held-out prim_x {out['heldout_primx_mm']}")
    if arm == "bnew":
        print(f"  vs big: {out['vs_big']}")


if __name__ == "__main__":
    main()
