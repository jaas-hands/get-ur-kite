"""Near-goal accuracy after K decoder calls (evaluation only; gate N1 of docs/cf3i_proposal.md, 2026-11-29).

Anushka's option (c): judge near-goal accuracy after K calls (default 3), each prediction fed back as the next start (wrist
and joints; inactive joints follow the start, as fixed_start), toward a fixed goal. Every system gets the same K calls from
the same first start: the benchmark's near-goal start (KITE noise at val_start_seed) on the same records as
transfer_benchmark.py. Pools: Allegro / Barrett / LEAP validation, the 105 held-out LEAP hands, Wuji, Shadow.

Per pool and system: mean corr_mm after each call. Per pair (ARM_s{k} vs REF_s{k}, same seed slot): paired bootstrap over
records of the mean difference after each call (wuji_per_example.paired_boot, 4000 resamples, 95 % CI). Writes nearcall.json.

    PYTHONPATH=src python scripts/decoder/benchmark/nearcall_benchmark.py --out '${GETKITE_RUNS}/nearcall_cf3i' --calls 3 \\
        --ref cf3e --systems cf3e_s0=... cf3itaillo_s0=... ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "diagnostics"))
from transfer_benchmark import (ANG_DEG, HD, POS_MM, SHADOW, SHADOW_AD, WUJI, FrozenPsi, build_bank, load_config,  # noqa: E402
                                load_pool, load_system, paths, score, sg_index, sg_to, start_noise)
from wuji_per_example import paired_boot  # noqa: E402
from getkite.decoder.multifamily import fixed_start  # noqa: E402

REPO = Path(paths.REPO)
BASE = "configs/decoder/scratch/c3_psi50k_10x_wrist_leapval105.json"  # val pools + the 105 held-out LEAP pool
KINDS = {"joint_contact_get": "j1", "direct_worldaux_v1": "direct_worldaux", "direct_frozentrunk_d1": "direct_worldaux"}


def restart(bank, rec, sg, o):
    cv = bank.coord_valid[rec.r]
    return type(sg)(o["qc"], o["t"], o["R"], torch.where(rec.active & cv, rec.qc2, o["qc"]), sg.tg, sg.Rg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", nargs="+", required=True, help="name_s{k}=checkpoint")
    ap.add_argument("--ref", default="cf3e", help="reference system prefix (pairs ARM_s{k} with REF_s{k})")
    ap.add_argument("--calls", type=int, default=3)
    a = ap.parse_args()
    out = Path(paths.expand(a.out)); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(str(REPO / BASE), []); cfg["surface_sampling"] = "hand_frame"
    torch.manual_seed(0)
    noise = start_noise(cfg)
    bank = build_bank({**cfg, "robots": cfg["robots"] + [WUJI, SHADOW]}, dev)
    fam = np.array([str(x) for x in bank.family], dtype=object)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    systems = {}
    for sp in a.systems:
        n, p = sp.split("=", 1); p = paths.expand(p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        kind = KINDS[ck["kind"]]; del ck
        systems[n] = load_system(n, {"kind": kind, "ckpt": p}, dev, "hand_frame")[0]
    scfg = {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG}
    pools = {"val": cfg["val"], "leap_heldout_105": cfg["extra_eval"]["leap_heldout"],
             "wuji": [{"kind": "kite", "robot": "wujihand_right", "npz": f"{HD}/wujihand_right_eval.npz"}],
             "shadow": [{"kind": "kite", "robot": "shadow_hand_right", "npz": str(SHADOW_AD / "shadow_eval.npz")}]}
    R = {"_meta": {"calls": a.calls, "ref": a.ref, "systems": list(systems), "start_noise": noise,
                   "val_start_seed": cfg["val_start_seed"], "base": BASE}}
    for pn, spec in pools.items():
        rec = load_pool(spec, bank).to(dev)
        sg0 = sg_to(fixed_start(bank, rec, cfg["val_start_seed"], **noise), dev)
        with torch.no_grad():
            z = torch.cat([psi(rec.c_pos[s:s + 256], rec.c_normal[s:s + 256], rec.c_valid[s:s + 256]) for s in range(0, len(rec), 256)])
        per = {}
        for n, S in systems.items():
            sg, calls = sg0, []
            for _ in range(a.calls):
                with torch.no_grad():
                    parts = [S.predict(bank, rec.r[s:s + 256], sg_index(sg, slice(s, s + 256)), z[s:s + 256],
                                       contacts=(rec.c_pos[s:s + 256], rec.c_normal[s:s + 256], rec.c_valid[s:s + 256]))
                             for s in range(0, len(rec), 256)]
                    o = {k: torch.cat([x[k] for x in parts]) for k in ("qc", "R", "t")}
                    calls.append(score(bank, rec, rec.r, sg0, o["qc"], o["R"], o["t"], scfg)["corr_mm"].float().cpu().numpy())
                sg = restart(bank, rec, sg, o)
            per[n] = calls
        fo = fam[rec.r.cpu().numpy().astype(int)]
        for f in sorted(set(fo)):
            sel = fo == f
            key = f if pn in ("val", "wuji", "shadow") else pn
            F = {"n": int(sel.sum()), "mean_corr_mm_per_call": {n: [round(float(c[sel].mean()), 4) for c in v] for n, v in per.items()},
                 "paired_vs_ref": {}}
            for n in per:
                base, _, sfx = n.rpartition("_s")
                if base == a.ref or f"{a.ref}_s{sfx}" not in per:
                    continue
                r = per[f"{a.ref}_s{sfx}"]
                F["paired_vs_ref"][n] = [paired_boot(per[n][k][sel], r[k][sel]) for k in range(a.calls)]
            R[key] = F
            print(pn, key, {n: F["mean_corr_mm_per_call"][n][-1] for n in per}, flush=True)
        (out / "nearcall.json").write_text(json.dumps(R, indent=1))
    print("wrote", out / "nearcall.json", flush=True)


if __name__ == "__main__":
    main()
