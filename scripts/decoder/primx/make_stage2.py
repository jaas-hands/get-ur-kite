"""Big-run Stage 2: students on the Stage-1 data with the Stage-1 teachers (docs/bigdata_proposal.md 0b / 0c, Design A).
Configs for BOTH possible Stage-1 picks are written now (x1600 and x3200), before any Stage-1 result; only the picked one is
launched. Launch needs the go defined for 2026-11-29 night (Aryan's Claude may approve in the user's place after a Stage-1
PICK; STOP -> nothing launches).

  S-new  (s2_snew_{pick}_hf*): frozen CF-3e (cf3e_long_hf*) + ONE change: the picked arm's extra generated bodies (25 records
         each, as P0000-P0799) with its 3 Stage-1 teachers (s1_{pick}_hf*) replacing the 3 D1-bv teachers; CF2 x3 kept.
  B-new  (s2_bnew_{pick}_hf*): big (cf3f_big_hf*, 256x6x8) + the same change.
Both: ema_decay 0.999 (tracking only; gates on raw best.pt), held-out prim_x X2400-X2449 logged as extra_eval "primx_heldout"
(never training / selection), 100k steps, same seeds, selection, frame (canonical, rule E), alpha 0.5. Asserted: only robots,
train, extra_eval, distill_teachers, ema_decay, out_dir, _note differ from the source config.

GATE (fixed here before launch; implemented in scripts/decoder/primx/stage2_gate.py, committed before any Stage-2 result).
Per arm, per seed, arm - CF-3e of the same seed, re-scored in the same jobs; seeds never pooled.
  Q1 source:  Allegro / Barrett / LEAP corr_mm point estimate <= +0.20 mm in every seed.
  Q2 105:     105-pool corr_mm point estimate <= +0.20 mm in every seed.
  Q3 new families: new-family score (mean over Wuji, Shadow + 7 external hands of the corr_mm difference) < 0 in >= 2/3 seeds
              AND >= 5 of 9 hands significantly better (95 % CI upper < 0) in >= 2/3 seeds AND no seed with Wuji > +0.54 or
              Shadow > +0.82 mm.
  Q4 held-out old bodies (P0800-P0849, training-log eval at the selected checkpoint): <= +0.14 mm in every seed.
  PASS = Q1 and Q2 and Q3 and Q4. Reported, not gating: wrist, 360 pool, held-out prim_x, motivating (Wuji, Shadow, schunk,
  sharpa, metahand) vs non-motivating (ability, inspire, xhand, aero) hand split, EMA checkpoints, B-new vs big.
EXTENSION RULE (fixed here; scripts/decoder/primx/stage2_extend.py): an arm whose held-out prim_x contact_mm has a negative
least-squares slope over its last 5 evaluations (90k-100k) in >= 2/3 seeds is resumed from last.pt to 200k (best.pt / ema_best.pt
/ DONE first copied to *_100k); the 100k gated checkpoint and the extended best are both reported.

    python scripts/decoder/primx/make_stage2.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC, BM = REPO / "configs/decoder/scratch", REPO / "configs/decoder/benchmark"
SFX = ("", "_s1", "_s2")
D = "${GETKITE_DATASET}"
PICKS = {"x1600": [f"X{i:04d}" for i in range(0, 800)], "x3200": [f"X{i:04d}" for i in range(0, 2400)]}
HELDOUT = [f"X{i:04d}" for i in range(2400, 2450)]
SOURCES = {"snew": "cf3e_long_hf", "bnew": "cf3f_big_hf"}


def make(src, arm, pick, sfx):
    ids = PICKS[pick]
    c = copy.deepcopy(src)
    have = {r.get("hand_dir") for r in c["robots"]}
    new_rob = [{"kind": "leap", "hand_dir": f"{D}/prim_x/hands/{h}"} for h in ids + HELDOUT]
    assert not any(r["hand_dir"] in have for r in new_rob)
    c["robots"] = c["robots"] + new_rob
    c["train"] = c["train"] + [{"kind": "leap", "npz": f"{D}/prim_x/examples/kite_code/train/{h}.npz", "rows": [0, 25]} for h in ids]
    c["extra_eval"] = dict(c["extra_eval"])
    c["extra_eval"]["primx_heldout"] = [{"kind": "leap", "npz": f"{D}/prim_x/examples/kite_code/heldout/{h}.npz"} for h in HELDOUT]
    t = list(src["distill_teachers"])
    d1 = [x for x in t if "/d1_bv_long_hf" in x]
    assert len(d1) == 3 and len(t) == 6
    new_t = [f"${{GETKITE_RUNS}}/s1_{pick}_hf{s}/best.pt" for s in SFX]
    c["distill_teachers"] = [new_t[d1.index(x)] if x in d1 else x for x in t]
    c["ema_decay"] = 0.999
    c["out_dir"] = f"${{GETKITE_RUNS}}/s2_{arm}_{pick}_hf{sfx}"
    c["_note"] = (f"Big-run Stage 2 {arm} (2026-11-29): {SOURCES[arm]}{sfx} + {len(ids)} prim_x bodies x 25 records with the Stage-1 "
                  f"s1_{pick} teachers replacing D1-bv (CF2 x3 kept); EMA tracked. docs/bigdata_proposal.md. Made by scripts/decoder/primx/make_stage2.py.")
    diff = sorted(k for k in set(src) | set(c) if src.get(k) != c.get(k))
    assert diff == ["_note", "distill_teachers", "ema_decay", "extra_eval", "out_dir", "robots", "train"], diff
    assert c["val"] == src["val"] and not any(h in x["npz"] for x in c["train"] for h in HELDOUT)
    return c


def bench(pick):
    for suf in ("", "_leapval105", "_leap360"):
        p = BM / f"transfer_v1_cf3flong{suf}.json"
        bigp = BM / f"transfer_v1_cf3fbig{suf}.json"
        b = json.loads(p.read_text())
        big = json.loads(bigp.read_text())["systems"] if bigp.exists() else None
        sy = {}
        for s in range(3):
            sx = "" if s == 0 else f"_s{s}"
            sy[f"cf3e_s{s}"] = b["systems"][f"cf3e_s{s}"]
            sy[f"cf3fbig_s{s}"] = big[f"cf3fbig_s{s}"] if big else {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3f_big_hf{sx}/best.pt"}
            for arm in SOURCES:
                sy[f"s2{arm}{pick}_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/s2_{arm}_{pick}_hf{sx}/best.pt"}
        b["systems"] = sy
        b["out_dir"] = f"${{GETKITE_RUNS}}/transfer_benchmark_v1_stage2_{pick}{suf}"
        b["_note"] = f"Big-run Stage 2 ({pick}): S-new / B-new vs CF-3e and big, re-scored in the same job; docs/bigdata_proposal.md."
        (BM / f"transfer_v1_stage2_{pick}{suf}.json").write_text(json.dumps(b, indent=1))


def main():
    for pick in PICKS:
        for arm, base in SOURCES.items():
            for sfx in SFX:
                src = json.loads((SC / f"{base}{sfx}.json").read_text())
                (SC / f"s2_{arm}_{pick}_hf{sfx}.json").write_text(json.dumps(make(src, arm, pick, sfx), indent=1))
        bench(pick)
        print(f"{pick}: s2_snew / s2_bnew configs (3 seeds each) + benchmarks transfer_v1_stage2_{pick}*")


if __name__ == "__main__":
    main()
