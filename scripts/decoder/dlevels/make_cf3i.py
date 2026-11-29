"""CF-3i fine-tunes (docs/cf3i_proposal.md). Arm (A) cf3i_taillo: the CF-3h tail arm (cf3h_tail_hf*) with ONE change, a third of
its learning rates (decoder 3e-5 -> 1e-5, contacts 1e-4 -> 3e-5). Everything else, init from CF-3e of the same seed included,
is the CF-3h tail config, byte for byte. Arm (B) is added here once it is predeclared.

    python scripts/decoder/dlevels/make_cf3i.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
SFX = ("", "_s1", "_s2")
TAILLO = {"lr": 1e-5, "contacts_lr": 3e-5}


def main():
    for s, sfx in enumerate(SFX):
        src = json.loads((SC / f"cf3h_tail_hf{sfx}.json").read_text())
        assert src["lr"] == 3e-5 and src["contacts_lr"] == 1e-4 and src["start_tail_frac"] == 0.2
        c = copy.deepcopy(src) | TAILLO
        c["out_dir"] = f"${{GETKITE_RUNS}}/cf3i_taillo_hf{sfx}"
        c["_note"] = (f"CF-3i (A) taillo (2026-11-29): cf3h_tail_hf{sfx} with {TAILLO}. docs/cf3i_proposal.md. "
                      "Made by scripts/decoder/dlevels/make_cf3i.py.")
        diff = {k for k in set(src) | set(c) if src.get(k) != c.get(k)} - {"_note", "out_dir"}
        assert diff == set(TAILLO), diff
        (SC / f"cf3i_taillo_hf{sfx}.json").write_text(json.dumps(c, indent=1))
        print(f"cf3i_taillo_hf{sfx}: changed {sorted(diff)} vs cf3h_tail_hf{sfx}")

    BE = REPO / "configs/decoder/benchmark"
    for pool in ("", "_leapval105"):  # readout benchmarks: (A), CF-3e (reference) and the CF-3h tail / ctrl, in the same run
        ref = json.loads((BE / f"transfer_v1_cf3e{pool}.json").read_text())
        systems = {}
        for s, sfx in enumerate(SFX):
            systems[f"cf3e_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3e_long_hf{sfx}/best.pt"}
            systems[f"cf3itaillo_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3i_taillo_hf{sfx}/best.pt"}
            for arm in ("tail", "ctrl"):
                systems[f"cf3h{arm}_s{s}"] = {"kind": "j1", "ckpt": f"${{GETKITE_RUNS}}/cf3h_{arm}_hf{sfx}/best.pt"}
        for wide in ("", "_wide3x"):
            b = {"_note": ("CF-3i (A) vs CF-3e (gate reference) with the CF-3h tail / ctrl, same run; docs/cf3i_proposal.md. "
                           + ("Starts at 3x KITE noise: W. " if wide else "Near-goal starts: N2, T1. ") + "Made by make_cf3i.py."),
                 "base_config": ref["base_config"], "surface_sampling": ref["surface_sampling"],
                 "out_dir": f"${{GETKITE_RUNS}}/transfer_benchmark_v1_cf3i{pool}{wide}", "shadow_pool": ref["shadow_pool"],
                 **({"start_noise_mult": 3.0} if wide else {}), "systems": systems}
            (BE / f"transfer_v1_cf3i{pool}{wide}.json").write_text(json.dumps(b, indent=1))
            print("benchmark", f"transfer_v1_cf3i{pool}{wide}")


if __name__ == "__main__":
    main()
