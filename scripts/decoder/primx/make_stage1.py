"""Big-run Stage 1: teacher ladder (docs/bigdata_proposal.md, "Stage 1"; user-approved 2026-11-29 to run automatically after
Stage 0 passes). Each arm = D1-bv (d1_bv_long_hf*, native frame, 128x4, 100k steps, 3 seeds) + ONE change: extra generated
training bodies, 25 records each (rows [0, 25), as D1-bv's P0000-P0799). Family shares unchanged (BalancedSampler: prim keeps
25 % of batches), so the old 800 bodies get fewer visits as bodies are added (reported via held-out old bodies, not compensated).

  T800 (reference, exists: d1_bv_long_hf*) | s1_same1600: + P0900-P1699 (same generator, data/prim_more)
  s1_x1600: + X0000-X0799 (prim_x)          | s1_x3200:    + X0000-X2399 (prim_x)
Every arm also gets the held-out prim_x bodies X2400-X2449 as an extra_eval pool ("primx_heldout", logged only: never used for
training or selection). Selection (source val), val pools, model, losses, optimiser, steps, seeds unchanged (asserted).

DECISION RULE (fixed here before launch; implemented in scripts/decoder/primx/stage1_readout.py):
  new-family score (per seed) = mean over 9 hands (Wuji, Shadow, ability, inspire, xhand, schunk, metahand, sharpa, aero) of the
  corr_mm difference arm - T800 (same seed, paired, re-scored in the same jobs).
  eligible(arm) = no seed where source val (Allegro, Barrett, LEAP) or the 105 pool corr_mm is worse than T800 by > 0.20 mm.
  STOP if both prim_x arms are worse than s1_same1600 on the new-family score in >= 2/3 seeds, or if no prim_x arm is eligible.
  Otherwise PICK the eligible prim_x arm whose score is lower in >= 2/3 seeds (if only one is eligible, that one); s1_x3200 wins
  ties. Reported, not deciding: held-out old bodies, held-out prim_x, 360 pool, wrist, the motivating / non-motivating hand split.

    python scripts/decoder/primx/make_stage1.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC, BM = REPO / "configs/decoder/scratch", REPO / "configs/decoder/benchmark"
SFX = ("", "_s1", "_s2")
D = "${GETKITE_DATASET}"
ARMS = {"same1600": ("prim_more", [f"P{i:04d}" for i in range(900, 1700)]),
        "x1600": ("prim_x", [f"X{i:04d}" for i in range(0, 800)]),
        "x3200": ("prim_x", [f"X{i:04d}" for i in range(0, 2400)])}
HELDOUT = [f"X{i:04d}" for i in range(2400, 2450)]


def make(src, arm, sfx):
    root, ids = ARMS[arm]
    c = copy.deepcopy(src)
    have = {r.get("hand_dir") for r in c["robots"]}
    new_rob = [{"kind": "leap", "hand_dir": f"{D}/{root}/hands/{h}"} for h in ids]
    new_rob += [{"kind": "leap", "hand_dir": f"{D}/prim_x/hands/{h}"} for h in HELDOUT]
    assert not any(r["hand_dir"] in have for r in new_rob)
    c["robots"] = c["robots"] + new_rob
    c["train"] = c["train"] + [{"kind": "leap", "npz": f"{D}/{root}/examples/kite_code/train/{h}.npz", "rows": [0, 25]} for h in ids]
    c["extra_eval"] = dict(c["extra_eval"])
    c["extra_eval"]["primx_heldout"] = [{"kind": "leap", "npz": f"{D}/prim_x/examples/kite_code/heldout/{h}.npz"} for h in HELDOUT]
    c["out_dir"] = f"${{GETKITE_RUNS}}/s1_{arm}_hf{sfx}"
    c["_note"] = (f"Big-run Stage 1 teacher ladder (2026-11-29): D1-bv (d1_bv_long_hf{sfx}) + {len(ids)} generated bodies from {root} "
                  "x 25 records; held-out prim_x X2400-X2449 logged only. docs/bigdata_proposal.md. Made by scripts/decoder/primx/make_stage1.py.")
    diff = sorted(k for k in set(src) | set(c) if src.get(k) != c.get(k))
    assert diff == ["_note", "extra_eval", "out_dir", "robots", "train"], diff
    assert c["val"] == src["val"] and c.get("seed") == src.get("seed")
    tr = {t["npz"] for t in c["train"]}
    assert not any(h in t for t in tr for h in HELDOUT), "held-out prim_x leaked into training"
    return c


def bench():
    for suf in ("", "_leapval105", "_leap360"):
        p = BM / f"transfer_v1_cf3flong{suf}.json"
        if not p.exists():
            continue
        b = json.loads(p.read_text())
        sy = {}
        for s in range(3):
            sx = "" if s == 0 else f"_s{s}"
            for k in ("d1bv", "cf3e"):
                sy[f"{k}_s{s}"] = b["systems"][f"{k}_s{s}"]
            for arm in ARMS:
                sy[f"s1{arm}_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/s1_{arm}_hf{sx}/best.pt"}
        b["systems"] = sy
        b["out_dir"] = f"${{GETKITE_RUNS}}/transfer_benchmark_v1_stage1{suf}"
        b["_note"] = "Big-run Stage 1 teacher ladder vs T800 (D1-bv) and CF-3e, re-scored in the same job; docs/bigdata_proposal.md."
        (BM / f"transfer_v1_stage1{suf}.json").write_text(json.dumps(b, indent=1))


def main():
    for sfx in SFX:
        src = json.loads((SC / f"d1_bv_long_hf{sfx}.json").read_text())
        for arm in ARMS:
            (SC / f"s1_{arm}_hf{sfx}.json").write_text(json.dumps(make(src, arm, sfx), indent=1))
            print(f"s1_{arm}_hf{sfx or '_s0'} written")
    bench()
    print("benchmark configs transfer_v1_stage1{,_leapval105,_leap360}.json")


if __name__ == "__main__":
    main()
