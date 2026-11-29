"""Arm (C) src10x (Anushka's design, predeclared on her side before any training; run on Aryan's compute, 2026-11-29). The CF-3h
ctrl fine-tune (cf3h_ctrl_hf*: CF-3e of the same seed, 20k steps, LR 3e-5 / 1e-4, final checkpoint, KITE-noise starts) with ONE
change: extra source-hand training records appended to the train pool (family-balanced sampler unchanged):
  * Allegro / Barrett: scripts/kite_family/gen_kite_family.py --robot {allegro_right,barrett} --n 180000 --seed 404
    -> ${GETKITE_DATA}/multifamily_src10x/{robot}_train_extra_s404.npz (200k per hand with the existing 20k);
  * LEAP: kite_data.generate --regime kite_code --seed 2 --splits train --per-hand train=3750 on CF-3e's own 48 LEAP training
    hands -> ${GETKITE_DATA}/multifamily_src10x/leap_kite_code_s2/train/<hand>.npz.
Prim bodies unchanged. Configs: configs/decoder/scratch/cf3i_src10x_hf{,_s1,_s2}.json.

    python scripts/decoder/dlevels/make_src10x.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
SFX = ("", "_s1", "_s2")
D = "${GETKITE_DATA}/multifamily_src10x"


def main():
    for s, sfx in enumerate(SFX):
        src = json.loads((SC / f"cf3h_ctrl_hf{sfx}.json").read_text())
        assert src.get("start_tail_frac") == 0.0 and src["lr"] == 3e-5
        leap = sorted(e["npz"].rsplit("/", 1)[1][:-4] for e in src["train"] if e.get("kind") == "leap" and "/prim/" not in e["npz"])
        assert len(leap) == 48, len(leap)
        extra = [{"kind": "kite", "robot": r, "npz": f"{D}/{r}_train_extra_s404.npz"} for r in ("allegro_right", "barrett")]
        extra += [{"kind": "leap", "npz": f"{D}/leap_kite_code_s2/train/{h}.npz"} for h in leap]
        c = copy.deepcopy(src)
        c["train"] = src["train"] + extra
        c["out_dir"] = f"${{GETKITE_RUNS}}/cf3i_src10x_hf{sfx}"
        c["_note"] = (f"Arm (C) src10x (2026-11-29, Anushka's design): cf3h_ctrl_hf{sfx} + {len(extra)} extra source-hand train entries "
                      "(Allegro/Barrett +180k each at seed 404; 48 LEAP hands +3750 each at kite_code seed 2). Made by make_src10x.py.")
        diff = {k for k in set(src) | set(c) if src.get(k) != c.get(k)} - {"_note", "out_dir"}
        assert diff == {"train"} and c["train"][:len(src["train"])] == src["train"], diff
        (SC / f"cf3i_src10x_hf{sfx}.json").write_text(json.dumps(c, indent=1))
        print(f"cf3i_src10x_hf{sfx}: train {len(src['train'])} -> {len(c['train'])} entries; only 'train' changed vs cf3h_ctrl_hf{sfx}")


if __name__ == "__main__":
    main()
