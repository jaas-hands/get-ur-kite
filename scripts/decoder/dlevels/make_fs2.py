"""FS v2 (docs/fs_finger_starts_proposal.md, amendment ~04:00): BW-1 from scratch with KITE sample_random_q finger starts.
Each FS v2 config = the BW-1 config of the same seed (configs/decoder/scratch/bw1_hf{,_s1,_s2}.json, made by make_bw1.py at
23a5b00; seeds s0-s2 only) with ONLY these changes:
  (1) start_fs2_frac 0.40 (finger starts on 40 % of examples, full weight; train_joint.fs2_finger_starts);
  (2) snapshot_steps [25000, 50000, 60000, 80000, 100000] (25k / 50k for the offline checks; the fixed checkpoint is the
      final 100k raw);
  (3) out_dir ${GETKITE_RUNS}/fs2_hf{,_s1,_s2} and _note.
F30 (start_wide_frac 0.3) is NOT made here (only if the NH stage-2 P1 triggers it). The script ASSERTS that only these keys
differ from the BW-1 config.

    python scripts/decoder/dlevels/make_fs2.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
SEEDS = {0: "", 1: "_s1", 2: "_s2"}
ALLOWED = {"start_fs2_frac", "snapshot_steps", "out_dir", "_note"}


def make(src, sfx):
    assert src["start_wide_frac"] == 0.5 and src["start_wide_scale"] == 3.0 and src["snapshot_steps"] == [60000, 80000, 100000]
    assert not src.get("start_open_frac") and not src.get("start_fs2_frac") and not src.get("start_tail_frac")
    assert int(src.get("cl_unroll_k") or 1) == 1 and not src.get("distill_teachers")
    c = copy.deepcopy(src)
    c["start_fs2_frac"] = 0.40
    c["snapshot_steps"] = [25000, 50000, 60000, 80000, 100000]
    c["out_dir"] = "${GETKITE_RUNS}/fs2_hf" + sfx
    c["_note"] = (f"FS v2 (docs/fs_finger_starts_proposal.md, amendment 2026-12-02 ~04:00): bw1_hf{sfx} + KITE sample_random_q "
                  f"finger starts on 40 % of examples (active finger joints only), full weight. Made by scripts/decoder/dlevels/make_fs2.py.")
    diff = {k for k in set(c) | set(src) if c.get(k) != src.get(k)}
    assert diff <= ALLOWED, diff - ALLOWED
    return c


def main():
    for seed, sfx in SEEDS.items():
        src = json.loads((SC / f"bw1_hf{sfx}.json").read_text())
        c = make(src, sfx)
        out = SC / f"fs2_hf{sfx}.json"
        out.write_text(json.dumps(c, indent=1) + "\n")
        print(out.relative_to(REPO), "seed", c.get("seed", 0))


if __name__ == "__main__":
    main()
