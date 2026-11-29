"""Recovery from lag, Step 1b (evaluation only; user-approved 2026-11-28): does KITE's own released decoder break at the same
start-noise multiple as CF-3e? Both were trained with KITE's start recipe (wrist N(0, 5 mm), rotation N(0, 5 deg), joints
N(0, 5 % of range)), so the lag limit may be built into the recipe rather than specific to CF-3e.

Same setup as lag_robustness_eval.py (same base config, start seed, k = 1, 2, 3, 4, 6, same `score`), restricted to records
whose robot has its own head in KITE's release (checked per record by robot name; others are skipped): source val
(Allegro / Barrett / LEAP, whichever KITE has a head for) and Wuji. KITE's heads are IN-FAMILY for these robots and trained
jointly with psi for far more samples (advantage, labelled). CF-3e s0-2 (frozen) scored on the identical records and starts.
Readouts per pool and k: corr_mm, corr_success, wrist_mm, single call and repeated calls (prediction fed back as the next
start, up to 4 calls). Descriptive: no gate. Reading: KITE k3 - k1 gap vs CF-3e's on the same records.

    PYTHONPATH=src python scripts/decoder/benchmark/lag_kite_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from getkite.decoder import paths
from getkite.decoder.kite_reference import build_kite_bank, kite_predict
from getkite.decoder.multifamily import fixed_start
from getkite.decoder.train_scratch import build_bank, load_config, load_pool, start_noise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "diagnostics"))
from crossbody_heldout_eval import ANG_DEG, HD, POS_MM, WUJI, sg_index, sg_to  # noqa: E402
from transfer_benchmark import load_system, score  # noqa: E402

REPO = Path(paths.REPO)
KS = (1, 2, 3, 4, 6)
CALLS = 4
METRICS = ("corr_mm", "corr_success", "wrist_mm")
CF3E = "${GETKITE_RUNS}/frozen_cf3e_2026-11-27/cf3e_long_hf{sfx}/best.pt"


def feed(g, o):
    return type(g)(**{**{f: getattr(g, f) for f in g.__dataclass_fields__},
                      "qc1": o["qc"].to(g.qc1.dtype), "R1": o["R"].to(g.R1.dtype), "t1": o["t"].to(g.t1.dtype)})


def main():
    dev = torch.device("cuda")
    out = Path(paths.expand("${GETKITE_RUNS}/lag_kite_v1")); out.mkdir(parents=True, exist_ok=True)
    B = json.loads((REPO / "configs/decoder/benchmark/transfer_v1_leapval105.json").read_text())
    ss = B["surface_sampling"]
    cfg = load_config(str(REPO / "configs/decoder/scratch/c3_psi50k_10x_wrist_leapval105.json"), []); cfg["surface_sampling"] = ss
    torch.manual_seed(0); base = start_noise(cfg)
    bank = build_bank({**cfg, "robots": cfg["robots"] + [WUJI]}, dev)
    from getkite.decoder.train_scratch import FrozenPsi
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    kmodel, kmeta = build_kite_bank(cfg["kite_ckpt"], cfg["kite_root"], dev)
    cf = {s: load_system(f"cf3e_s{s}", {"kind": "j1", "ckpt": paths.expand(CF3E.replace("{sfx}", "" if s == 0 else f"_s{s}"))},
                         dev, ss)[0] for s in range(3)}
    pools = {"val": cfg["val"], "wuji": [{"kind": "kite", "robot": "wujihand_right", "npz": f"{HD}/wujihand_right_eval.npz"}]}
    scfg = {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG}
    R = {"ks": KS, "base_noise": base, "calls": CALLS, "kite_heads": kmeta["manipulators"],
         "advantage": "KITE heads are in-family for these robots and trained jointly with psi", "pools": {}}
    for pn, sp in pools.items():
        rec_d = load_pool(sp, bank).to(dev)
        names_all = [bank.names[i] for i in rec_d.r.cpu().numpy().astype(int)]
        res = {}
        for k in KS:
            nk = {"xyz_std": base["xyz_std"] * k, "rot_std_deg": base["rot_std_deg"] * k, "joint_frac": base["joint_frac"] * k}
            # starts drawn on the FULL pool (identical to lag_robustness_eval), then restricted to KITE-head robots
            sg_all = sg_to(fixed_start(bank, rec_d, cfg["val_start_seed"], **nk), dev)
            for rname in sorted(set(names_all)):
                if rname not in kmeta["manipulators"]:
                    continue
                ii = torch.as_tensor([j for j, n in enumerate(names_all) if n == rname], device=dev)
                rec, sg0 = rec_d.index(ii), sg_index(sg_all, ii)
                ri = int(rec.r[0])
                with torch.no_grad():
                    z = torch.cat([psi(rec.c_pos[b:b + 256], rec.c_normal[b:b + 256], rec.c_valid[b:b + 256]) for b in range(0, len(rec), 256)])
                systems = {"kite": None, **{f"cf3e_s{s}": S for s, S in cf.items()}}
                for sn, S in systems.items():
                    acc = {c: {m: [] for m in METRICS} for c in range(1, CALLS + 1)}
                    with torch.no_grad():
                        for b in range(0, len(rec), 256):
                            sl = slice(b, min(b + 256, len(rec)))
                            idx = torch.arange(sl.start, sl.stop, device=dev)
                            rb, g = rec.index(idx), sg_index(sg0, idx)
                            for c in range(1, CALLS + 1):
                                if S is None:
                                    qc, t, Rm = kite_predict(kmodel, kmeta, bank, ri, rb, g, dev)
                                    o = {"qc": qc, "R": Rm, "t": t}
                                else:
                                    o = S.predict(bank, rb.r, g, z[sl])
                                sc = score(bank, rb, rb.r, g, o["qc"], o["R"], o["t"], scfg)
                                for m in METRICS:
                                    acc[c][m].append(sc[m].float().cpu().numpy())
                                g = feed(g, o)
                    for c in acc:
                        v = {m: np.concatenate(x) for m, x in acc[c].items()}
                        res.setdefault(rname, {"n": len(rec)}).setdefault(sn, {}).setdefault(f"k{k}", {})[f"call{c}"] = \
                            {m: round(float(v[m].mean()), 4) for m in METRICS}
            print(pn, "k", k, "done", flush=True)
        R["pools"][pn] = res
    # reading: k3 - k1 single-call corr gap per robot, KITE vs CF-3e
    rd = {}
    for pn, res in R["pools"].items():
        for rname, d in res.items():
            rd[f"{pn}:{rname}"] = {sn: {"k1": d[sn]["k1"]["call1"]["corr_mm"], "k3": d[sn]["k3"]["call1"]["corr_mm"],
                                        "k6": d[sn]["k6"]["call1"]["corr_mm"],
                                        "gap_k3_minus_k1": round(d[sn]["k3"]["call1"]["corr_mm"] - d[sn]["k1"]["call1"]["corr_mm"], 3),
                                        "k3_best_of_calls": round(min(d[sn]["k3"][f"call{c}"]["corr_mm"] for c in range(1, CALLS + 1)), 3)}
                                   for sn in d if sn != "n"}
    R["reading"] = rd
    (out / "lag_kite.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(rd, indent=1))


if __name__ == "__main__":
    main()
