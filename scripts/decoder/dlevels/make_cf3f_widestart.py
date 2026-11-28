"""Wide-start arm (docs/wide_start_proposal.md, 2026-11-28), run on Aryan's compute: CF-3e (cf3e_long_hf*) with ONE change,
the training start distribution. Each training example's start is drawn with KITE's noise (5 mm / 5 deg / 5 % of joint range
per axis) with prob 0.5, or with every scale x3 with prob 0.5; on wide examples the teacher term uses the ground-truth target
(the teachers only trained on KITE-noise starts). Validation, checkpoint selection and the near-goal benchmark keep KITE's
noise. Fresh seeds 3-5 (switched from 0-2 on 2026-11-28 before any result, because Anushka's side runs the same arm on
seeds 0-2): this run is the fresh-seed confirmation. CF-3e exists only for seeds 0-2, so the benchmark systems pair arm seed
3/4/5 with CF-3e seed 0/1/2 (names cf3fwidestart_s0..2 -> runs cf3f_widestart_hf_s3..5), over the same records. Also writes
the benchmark configs: near-goal (standard + 105) and wide3x (same records, starts at 3x noise), CF-3e scored in the same run.

    python scripts/decoder/dlevels/make_cf3f_widestart.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC, BE = REPO / "configs/decoder/scratch", REPO / "configs/decoder/benchmark"
CHANGE = {"start_wide_mult": 3.0, "start_wide_frac": 0.5, "start_wide_teacher": "label"}
SFX = ("", "_s1", "_s2")            # CF-3e seeds 0-2 (the reference)
ARM_SEEDS = (3, 4, 5)              # arm seeds (fresh); arm seed ARM_SEEDS[i] is paired with CF-3e seed i


def main():
    src = json.loads((SC / "cf3e_long_hf.json").read_text())  # seed-0 config; the seed key is the only per-seed change
    for sfx in SFX[1:]:
        o = json.loads((SC / f"cf3e_long_hf{sfx}.json").read_text())
        assert {k for k in set(src) | set(o) if src.get(k) != o.get(k)} - {"_note", "out_dir"} == {"seed"}
    assert not any(k in src for k in CHANGE)
    for seed in ARM_SEEDS:
        c = copy.deepcopy(src) | CHANGE | {"seed": seed}
        c["out_dir"] = f"${{GETKITE_RUNS}}/cf3f_widestart_hf_s{seed}"
        c["_note"] = (f"Wide-start arm (2026-11-28), fresh seed {seed}: CF-3e (cf3e_long_hf, seed {seed}) + {CHANGE}. "
                      "docs/wide_start_proposal.md. Made by scripts/decoder/dlevels/make_cf3f_widestart.py.")
        diff = {k for k in set(src) | set(c) if src.get(k) != c.get(k)} - {"_note", "out_dir"}
        assert diff == set(CHANGE) | {"seed"}, diff
        (SC / f"cf3f_widestart_hf_s{seed}.json").write_text(json.dumps(c, indent=1))
        print(f"cf3f_widestart_hf_s{seed}: changed {sorted(diff)}")
    for pool in ("", "_leapval105"):
        ref = json.loads((BE / f"transfer_v1_cf3e{pool}.json").read_text())
        systems = {}
        for s, sfx in enumerate(SFX):
            systems[f"cf3e_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3e_long_hf{sfx}/best.pt"}
            systems[f"cf3fwidestart_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3f_widestart_hf_s{ARM_SEEDS[s]}/best.pt"}
        for wide in ("", "_wide3x"):
            b = {"_note": ("Wide-start arm vs CF-3e (gate reference, scored in this same run); docs/wide_start_proposal.md. "
                           + ("Starts at 3x KITE noise (same records): the predeclared gain W. " if wide else "Near-goal (KITE-noise) starts: Q1-Q5. ")
                           + "Made by scripts/decoder/dlevels/make_cf3f_widestart.py."),
                 "base_config": ref["base_config"], "surface_sampling": ref["surface_sampling"],
                 "out_dir": f"${{GETKITE_RUNS}}/transfer_benchmark_v1_cf3fwidestart{pool}{wide}", "shadow_pool": ref["shadow_pool"],
                 **({"start_noise_mult": 3.0} if wide else {}), "systems": systems}
            (BE / f"transfer_v1_cf3fwidestart{pool}{wide}.json").write_text(json.dumps(b, indent=1))
            print("benchmark", f"transfer_v1_cf3fwidestart{pool}{wide}")


if __name__ == "__main__":
    main()
