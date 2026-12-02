"""FS (docs/fs_finger_starts_proposal.md): BW-1 from scratch with finger starts. Each FS config = the BW-1 config of the same
seed (configs/decoder/scratch/bw1_hf{,_s1,_s2,_s3}.json, made by make_bw1.py at 23a5b00) with ONLY these changes:
  (1) finger starts: start_open_frac 0.30 (Anushka's open_fingers, 4f74016 keys and defaults: start_open_max 0.5,
      start_open_flat_prob 0.5, start_open_weight "inv_mult"), start_open_sym_share 0.5 (half of the finger starts use the
      symmetric rule, start_open_sym_lo -0.10, start_open_sym_hi 0.25);
  (2) snapshot_steps [25000, 50000, 60000, 80000, 100000] (25k / 50k added for the offline exp-5 evaluations; the fixed
      checkpoint is the final 100k raw);
  (3) out_dir ${GETKITE_RUNS}/fs_hf{,_s1,_s2,_s3} (arm F) or fs30_hf{...} (arm F30), and _note;
  (4) arm F30 only (added only if the NH stage-2 P1 shows BW-1 significantly worse): start_wide_frac 0.3;
  (5) --ctl: the fresh flag-off control of that arm (Aryan 2026-12-02 "go with fresh controls", after test f failed): the same
      config with start_open_frac 0.0 (no finger-start draw at all), out_dir fsctl_hf{...} / fs30ctl_hf{...}.
      SUPERSEDED (Aryan 2026-12-02 ~02:32, "remove control runs"): no fresh controls; --ctl is unused and its configs removed.
Seeds s0-s2 only (Aryan 2026-12-02 ~02:32, "make all training only 3 seeds"): bw1_hf, bw1_hf_s1, bw1_hf_s2.
The script ASSERTS that only these keys differ from the BW-1 config.

    python scripts/decoder/dlevels/make_fs.py [--f30] [--ctl]
"""
import argparse
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
SEEDS = {0: "", 1: "_s1", 2: "_s2"}  # s3 dropped (Aryan 2026-12-02 ~02:32)
FS = {"start_open_frac": 0.30, "start_open_max": 0.5, "start_open_flat_prob": 0.5, "start_open_weight": "inv_mult",
      "start_open_sym_share": 0.5, "start_open_sym_lo": -0.10, "start_open_sym_hi": 0.25}
ALLOWED = set(FS) | {"snapshot_steps", "out_dir", "_note", "start_wide_frac"}


def make(src, sfx, f30, ctl=False):
    assert src["start_wide_frac"] == 0.5 and src["start_wide_scale"] == 3.0 and src["snapshot_steps"] == [60000, 80000, 100000]
    assert not any(k in src for k in FS) and not src.get("start_tail_frac") and int(src.get("cl_unroll_k") or 1) == 1
    c = copy.deepcopy(src) | FS
    c["snapshot_steps"] = [25000, 50000, 60000, 80000, 100000]
    arm = ("fs30" if f30 else "fs") + ("ctl" if ctl else "") + "_hf"
    c["out_dir"] = "${GETKITE_RUNS}/" + arm + sfx
    if f30:
        c["start_wide_frac"] = 0.3
    if ctl:
        c["start_open_frac"] = 0.0
    c["_note"] = ((f"FS fresh control of arm {'F30' if f30 else 'F'} (docs/fs_finger_starts_proposal.md): the arm's config with "
                   f"start_open_frac 0 (finger starts off), same seed and code" if ctl else
                   f"FS arm {'F30' if f30 else 'F'} (docs/fs_finger_starts_proposal.md): bw1_hf{sfx} + finger starts (30 %: Anushka's "
                   f"open_fingers 4f74016, half of them our symmetric rule), joint weight 1/m on the finger-joint term")
                  + ("; 30 % of starts at x3" if f30 else "") + ". Made by scripts/decoder/dlevels/make_fs.py.")
    diff = {k for k in set(c) | set(src) if c.get(k) != src.get(k)}
    assert diff <= ALLOWED, diff - ALLOWED
    return c


def main():
    raise SystemExit("FS v1 is superseded by FS v2 (docs/fs_finger_starts_proposal.md, amendment 2026-12-02 ~04:00); "
                     "its configs are removed. Use scripts/decoder/dlevels/make_fs2.py.")
    ap = argparse.ArgumentParser(); ap.add_argument("--f30", action="store_true"); ap.add_argument("--ctl", action="store_true"); a = ap.parse_args()
    for seed, sfx in SEEDS.items():
        src = json.loads((SC / f"bw1_hf{sfx}.json").read_text())
        c = make(src, sfx, a.f30, a.ctl)
        out = SC / (("fs30" if a.f30 else "fs") + ("ctl" if a.ctl else "") + f"_hf{sfx}.json")
        out.write_text(json.dumps(c, indent=1) + "\n")
        print(out.relative_to(REPO), "seed", c.get("seed", 0))


if __name__ == "__main__":
    main()
