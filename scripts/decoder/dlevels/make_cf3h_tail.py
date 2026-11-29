"""Tail-start fine-tune of CF-3e (docs/cf3h_tail_finetune.md, 2026-11-29), run on Aryan's compute. Two arms x CF-3e seeds 0-2,
each initialised from CF-3e of the same seed (cf3e_long_hf{,_s1,_s2}/best.pt, step 95k) and fine-tuned 20k steps at 1/10 of
CF-3e's peak learning rates (fresh AdamW, 500 warmup, cosine), final checkpoint selected (predeclared):
  * cf3h_tail_hf*: 20 % of training starts drawn at KITE noise x m, m ~ log-uniform[1, 8], ground-truth target in the teacher
    term on those, per-example loss weight 1/m^2; the other 80 % exactly as CF-3e (KITE noise, six-teacher distillation);
  * cf3h_ctrl_hf*: the control, the same fine-tune with no tail (separates the tail from the extra low-LR steps);
  * cf3h_tailm_hf*: the predeclared fallback (2026-11-29), the tail arm with loss weight 1/m instead of 1/m^2; run only if the
    tail arm passes Q1 and Q2 but fails S1 or S2.
Everything else as CF-3e. Validation at KITE noise (reported). Also writes the benchmark configs: near-goal (standard + 105)
and wide3x (same records, starts at 3x KITE noise), CF-3e and both arms scored in the same run.

    python scripts/decoder/dlevels/make_cf3h_tail.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC, BE = REPO / "configs/decoder/scratch", REPO / "configs/decoder/benchmark"
SFX = ("", "_s1", "_s2")
FT = {"lr": 3e-5, "contacts_lr": 1e-4, "warmup_steps": 500, "total_steps": 20000, "select_final": True,
      "start_tail_max_mult": 8.0, "start_tail_weight": "inv_mult2"}
ARMS = {"tail": {"start_tail_frac": 0.2}, "ctrl": {"start_tail_frac": 0.0},
        # fallback (predeclared 2026-11-29, before any CF-3h result): run only if the tail arm passes Q1 and Q2 but fails S1 or S2
        "tailm": {"start_tail_frac": 0.2, "start_tail_weight": "inv_mult"}}


def main():
    src0 = json.loads((SC / "cf3e_long_hf.json").read_text())
    assert src0["lr"] == 3e-4 and src0["contacts_lr"] == 1e-3 and src0["total_steps"] == 100000
    for s, sfx in enumerate(SFX):
        src = json.loads((SC / f"cf3e_long_hf{sfx}.json").read_text())
        assert src.get("seed", 0) == s and not any(k in src for k in ("init_ckpt", "start_tail_frac", "start_wide_mult"))
        for arm, ch in ARMS.items():
            change = FT | ch | {"init_ckpt": f"${{GETKITE_RUNS}}/cf3e_long_hf{sfx}/best.pt"}
            c = copy.deepcopy(src) | change
            name = f"cf3h_{arm}_hf{sfx}"
            c["out_dir"] = f"${{GETKITE_RUNS}}/{name}"
            c["_note"] = (f"CF-3h {arm} (2026-11-29): CF-3e seed {s} fine-tuned, {change}. docs/cf3h_tail_finetune.md. "
                          "Made by scripts/decoder/dlevels/make_cf3h_tail.py.")
            diff = {k for k in set(src) | set(c) if src.get(k) != c.get(k)} - {"_note", "out_dir"}
            assert diff == {k for k in change if src.get(k) != change[k]}, diff  # only fine-tune keys differ from CF-3e
            (SC / f"{name}.json").write_text(json.dumps(c, indent=1))
            print(f"{name}: changed {sorted(diff)}")
    for pool in ("", "_leapval105"):
        ref = json.loads((BE / f"transfer_v1_cf3e{pool}.json").read_text())
        systems = {}
        for s, sfx in enumerate(SFX):
            systems[f"cf3e_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3e_long_hf{sfx}/best.pt"}
            for arm in ("tail", "ctrl"):  # the fallback arm (tailm), if run, gets its own readout configs
                systems[f"cf3h{arm}_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3h_{arm}_hf{sfx}/best.pt"}
        for wide in ("", "_wide3x"):
            b = {"_note": ("CF-3h tail fine-tune and its control vs CF-3e (gate reference, scored in this same run); "
                           "docs/cf3h_tail_finetune.md. "
                           + ("Starts at 3x KITE noise (same records): W. " if wide else "Near-goal (KITE-noise) starts: Q1-Q5. ")
                           + "Made by scripts/decoder/dlevels/make_cf3h_tail.py."),
                 "base_config": ref["base_config"], "surface_sampling": ref["surface_sampling"],
                 "out_dir": f"${{GETKITE_RUNS}}/transfer_benchmark_v1_cf3h{pool}{wide}", "shadow_pool": ref["shadow_pool"],
                 **({"start_noise_mult": 3.0} if wide else {}), "systems": systems}
            (BE / f"transfer_v1_cf3h{pool}{wide}.json").write_text(json.dumps(b, indent=1))
            print("benchmark", f"transfer_v1_cf3h{pool}{wide}")


if __name__ == "__main__":
    main()
