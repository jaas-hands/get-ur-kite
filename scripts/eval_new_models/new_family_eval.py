"""docs/shadow_offline_plan.md, stages 1-2: J1 decoders on hand families new to KITE and to our decoders (Shadow, and the 7
external hands when their adapters exist). Protocol of the team's transfer benchmark / external_hands_eval: fixed_start with
val_start_seed and KITE start noise (x1 near goal; x3 secondary), frozen psi, transfer_benchmark.score. Only the robots
that are scored go into the bank (the Allegro / Barrett / LEAP source robots need data that is not on this laptop); the
identity check (CF-3e s0-s2 reproduce the benchmark's Shadow corr_mm) guards that this does not change the result.

    PYTHONPATH=src python scripts/eval_new_models/new_family_eval.py --out OUT.json [--pool shadow_eval.npz] [--rows ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/decoder/benchmark")); sys.path.insert(0, str(REPO / "scripts/decoder/diagnostics"))
import external_hands_eval as X  # noqa: E402
from crossbody_heldout_eval import ANG_DEG, POS_MM, sg_index, sg_to  # noqa: E402
from transfer_benchmark import SHADOW, SHADOW_AD, load_system, score  # noqa: E402
from wuji_per_example import paired_boot  # noqa: E402
from getkite.decoder import paths  # noqa: E402
from getkite.decoder.multifamily import fixed_start  # noqa: E402
from getkite.decoder.train_scratch import FrozenPsi, build_bank, load_config, load_pool, start_noise  # noqa: E402

ROWS = {"cf3e_s0": "cf3e_long_hf", "cf3e_s1": "cf3e_long_hf_s1", "cf3e_s2": "cf3e_long_hf_s2",
        "bnew_tail_s0": "eval/bnew_tail_s0", "bnew_tail_s1": "eval/bnew_tail_s1", "bnew_tail_s2": "eval/bnew_tail_s2",
        "bw1_s0": "eval/bw1_s0", "bw1_s1": "eval/bw1_s1", "bw1_s2": "eval/bw1_s2", "bw1_s3": "eval/bw1_s3",
        "rt1_s0": "eval/rt1_s0", "rt1_s2": "eval/rt1_s2"}  # rt1: docs/rt1_eval_plan.md
METRICS = ("corr_mm", "corr_success", "compat_success", "wrist_mm", "wrist_deg")
REFS = ("cf3e_s0", "bnew_tail_s0")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default=str(SHADOW_AD / "shadow_eval.npz"), help="Shadow records (stage 1: shadow_eval.npz)")
    ap.add_argument("--rows", nargs="+", default=list(ROWS))
    ap.add_argument("--external", action="store_true", help="also the 7 external hands whose adapters exist")
    ap.add_argument("--mults", nargs="+", type=float, default=[1.0, 3.0])
    ap.add_argument("--refs", nargs="+", default=list(REFS), help="rows each other row is paired against (bootstrap)")
    ap.add_argument("--plan", default="docs/shadow_offline_plan.md")
    a = ap.parse_args()
    B = json.loads((REPO / "configs/decoder/benchmark/transfer_v1_leapval105.json").read_text())
    dev = torch.device("cuda")
    cfg = load_config(str(REPO / B["base_config"]), []); cfg["surface_sampling"] = B["surface_sampling"]
    torch.manual_seed(0); noise = start_noise(cfg)
    hands = [h for h in X.HANDS if (X.EXT / f"{h}_adapter" / f"{h}_eval.npz").exists()] if a.external else []
    bank = build_bank({**cfg, "robots": [SHADOW] + [X.spec(h) for h in hands]}, dev)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    ck = {n: paths.expand(f"${{GETKITE_RUNS}}/{ROWS[n]}/best.pt") for n in a.rows}
    sysm = {n: load_system(n, {"kind": "j1", "ckpt": c}, dev, B["surface_sampling"])[0] for n, c in ck.items()}
    scfg = {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG}
    pools = {"shadow": [{"kind": "kite", "robot": "shadow_hand_right", "npz": a.pool}]}
    pools.update({h: [{"kind": "kite", "robot": f"{h}_right", "npz": str(X.EXT / f"{h}_adapter" / f"{h}_eval.npz")}] for h in hands})
    R = {"plan": a.plan, "rows": {n: {"run_dir": ROWS[n], "sha256": sha(ck[n])} for n in a.rows},
         "pool_files": {p: {"npz": s[0]["npz"], "sha256": sha(s[0]["npz"])} for p, s in pools.items()},
         "psi": {"kite_ckpt": cfg["kite_ckpt"], "sha256_16": sha(paths.expand(cfg["kite_ckpt"]))[:16]},
         "start": {"val_start_seed": cfg["val_start_seed"], "noise_x1": noise}, "results": {}}
    for pn, sp in pools.items():
        rec = load_pool(sp, bank).to(dev)
        with torch.no_grad():
            z = torch.cat([psi(rec.c_pos[s:s + 256], rec.c_normal[s:s + 256], rec.c_valid[s:s + 256]) for s in range(0, len(rec), 256)])
        for m in a.mults:
            nz = {"xyz_std": noise["xyz_std"] * m, "rot_std_deg": noise["rot_std_deg"] * m, "joint_frac": noise["joint_frac"] * m}
            sg = sg_to(fixed_start(bank, rec, cfg["val_start_seed"], **nz), dev)
            per = {}
            with torch.no_grad():
                per["no_movement"] = {k: v.float().cpu().numpy() for k, v in score(bank, rec, rec.r, sg, sg.qc1, sg.R1, sg.t1, scfg).items()}
                for n, S in sysm.items():
                    o = [S.predict(bank, rec.r[b:b + 256], sg_index(sg, slice(b, b + 256)), z[b:b + 256]) for b in range(0, len(rec), 256)]
                    o = {k: torch.cat([x[k] for x in o]) for k in ("qc", "R", "t")}
                    per[n] = {k: v.float().cpu().numpy() for k, v in score(bank, rec, rec.r, sg, o["qc"], o["R"], o["t"], scfg).items()}
            F = {"n": len(rec)}
            for n, p in per.items():
                F[n] = {k: round(float(np.mean(p[k])), 4) for k in METRICS if k in p}
                for ref in a.refs:
                    if n != ref and ref in per and n != "no_movement":
                        F[n][f"minus_{ref}"] = paired_boot(p["corr_mm"], per[ref]["corr_mm"])
            R["results"].setdefault(pn, {})[f"x{m:g}"] = F
            print(pn, f"x{m:g}", {n: F[n]["corr_mm"] for n in per}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(R, indent=1)); print("wrote", a.out)


if __name__ == "__main__":
    main()
