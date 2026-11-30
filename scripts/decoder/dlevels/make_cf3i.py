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
TAILTEACH = {"start_tail_teacher_below": 2.0}  # arm (B), predeclared 2026-11-29: teacher term kept on tail starts with m < 2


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
        cb = copy.deepcopy(src) | TAILTEACH
        cb["out_dir"] = f"${{GETKITE_RUNS}}/cf3i_tailteach_hf{sfx}"
        cb["_note"] = (f"CF-3i (B) tailteach (2026-11-29): cf3h_tail_hf{sfx} with {TAILTEACH} (teacher term on tail starts with m < 2, "
                       "ground truth for m >= 2). docs/cf3i_proposal.md. Made by scripts/decoder/dlevels/make_cf3i.py.")
        diffb = {k for k in set(src) | set(cb) if src.get(k) != cb.get(k)} - {"_note", "out_dir"}
        assert diffb == set(TAILTEACH), diffb
        (SC / f"cf3i_tailteach_hf{sfx}.json").write_text(json.dumps(cb, indent=1))
        print(f"cf3i_tailteach_hf{sfx}: changed {sorted(diffb)} vs cf3h_tail_hf{sfx}")
        # arm (D) combo (predeclared 2026-11-30): (B)'s recipe + (C)'s extra source-hand records (cf3i_src10x_hf minus cf3h_ctrl_hf)
        ctrl = json.loads((SC / f"cf3h_ctrl_hf{sfx}.json").read_text())
        s10 = json.loads((SC / f"cf3i_src10x_hf{sfx}.json").read_text())
        assert s10["train"][:len(ctrl["train"])] == ctrl["train"] and ctrl["train"] == src["train"]
        extra = s10["train"][len(ctrl["train"]):]
        assert len(extra) == 50, len(extra)
        cd = copy.deepcopy(cb)
        cd["train"] = cb["train"] + extra
        cd["out_dir"] = f"${{GETKITE_RUNS}}/cf3i_combo_hf{sfx}"
        cd["_note"] = (f"CF-3i (D) combo (2026-11-30): cf3i_tailteach_hf{sfx} + the 50 src10x extra train entries of cf3i_src10x_hf{sfx}. "
                       "docs/cf3i_proposal.md. Made by scripts/decoder/dlevels/make_cf3i.py.")
        diffd = {k for k in set(src) | set(cd) if src.get(k) != cd.get(k)} - {"_note", "out_dir"}
        assert diffd == set(TAILTEACH) | {"train"}, diffd
        (SC / f"cf3i_combo_hf{sfx}.json").write_text(json.dumps(cd, indent=1))
        print(f"cf3i_combo_hf{sfx}: changed {sorted(diffd)} vs cf3h_tail_hf{sfx} (train +{len(extra)} entries)")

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
            sb = {k.replace("cf3itaillo", "cf3itailteach"): ({**v, "ckpt": v["ckpt"].replace("cf3i_taillo_hf", "cf3i_tailteach_hf")}
                                                             if k.startswith("cf3itaillo") else v) for k, v in systems.items()}
            bb = b | {"systems": sb, "out_dir": f"${{GETKITE_RUNS}}/transfer_benchmark_v1_cf3ib{pool}{wide}",
                      "_note": b["_note"].replace("CF-3i (A)", "CF-3i (B) tailteach")}
            (BE / f"transfer_v1_cf3ib{pool}{wide}.json").write_text(json.dumps(bb, indent=1))
            print("benchmark", f"transfer_v1_cf3ib{pool}{wide}")
            sd = {k.replace("cf3itaillo", "cf3icombo"): ({**v, "ckpt": v["ckpt"].replace("cf3i_taillo_hf", "cf3i_combo_hf")}
                                                         if k.startswith("cf3itaillo") else v) for k, v in systems.items()}
            bd = b | {"systems": sd, "out_dir": f"${{GETKITE_RUNS}}/transfer_benchmark_v1_cf3ic{pool}{wide}",
                      "_note": b["_note"].replace("CF-3i (A)", "CF-3i (D) combo")}
            (BE / f"transfer_v1_cf3ic{pool}{wide}.json").write_text(json.dumps(bd, indent=1))
            print("benchmark", f"transfer_v1_cf3ic{pool}{wide}")


if __name__ == "__main__":
    main()
