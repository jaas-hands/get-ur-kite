"""BW-1 (docs/bw1_proposal.md; approved by Aryan 2026-12-01): B-new size and data (s2_bnew_x3200_hf at db0677e) trained from
scratch on ground truth only, with the CF-3S lag-robustness starts. Changes from s2_bnew_x3200_hf, and nothing else:
  (1) distillation off: distill_teachers and distill_alpha removed (ground-truth targets only);
  (2) start_wide_frac 0.5, start_wide_scale 3.0 (half the training starts at x3 KITE start noise);
  (3) snapshot_steps [60000, 80000, 100000] (raw and EMA weights kept at those steps; ema_decay 0.999 is already in the source);
  (4) out_dir ${GETKITE_RUNS}/bw1_hf{,_s1,_s2,_s3}; seed 0-3 via the code's own "seed" key (absent = 0, as in her _s0 config);
  monitor_wide true: evaluation-only logging (x3 start-noise val / held-out pools at every eval; near vs wide training loss),
  declared in docs/bw1_proposal.md; it touches no training input or RNG (smoke (a') / (b)).
The script ASSERTS that only these keys differ from s2_bnew_x3200_hf.

    python scripts/decoder/dlevels/make_bw1.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
SEEDS = {0: "", 1: "_s1", 2: "_s2", 3: "_s3"}
ALLOWED = {"distill_teachers", "distill_alpha", "start_wide_frac", "start_wide_scale", "snapshot_steps", "monitor_wide",
           "out_dir", "seed", "_note"}


def make(src, seed, sfx):
    c = copy.deepcopy(src)
    assert "seed" not in src and "start_wide_frac" not in src and "snapshot_steps" not in src and "monitor_wide" not in src
    assert src["ema_decay"] == 0.999 and src["total_steps"] == 100000 and "init_ckpt" not in src
    del c["distill_teachers"], c["distill_alpha"]
    c["start_wide_frac"] = 0.5
    c["start_wide_scale"] = 3.0
    c["snapshot_steps"] = [60000, 80000, 100000]
    c["monitor_wide"] = True
    c["out_dir"] = f"${{GETKITE_RUNS}}/bw1_hf{sfx}"
    if seed:
        c["seed"] = seed
    c["_note"] = (f"BW-1 seed {seed} (2026-12-01): s2_bnew_x3200_hf (B-new size and data) from scratch, distillation off, 50 % of "
                  "starts at x3 start noise, snapshots 60k/80k/100k raw+EMA; docs/bw1_proposal.md. Made by "
                  "scripts/decoder/dlevels/make_bw1.py.")
    diff = {k for k in set(src) | set(c) if src.get(k) != c.get(k)}
    assert diff <= ALLOWED, diff - ALLOWED
    assert c.get("seed", 0) == seed
    assert not any(k.startswith("distill") for k in c), "no teachers anywhere in BW-1"
    return c


def main():
    src = json.loads((SC / "s2_bnew_x3200_hf.json").read_text())
    for seed, sfx in SEEDS.items():
        (SC / f"bw1_hf{sfx}.json").write_text(json.dumps(make(src, seed, sfx), indent=1))
        print(f"bw1_hf{sfx or '_s0'} written")


if __name__ == "__main__":
    main()
