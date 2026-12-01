"""BW-1 offline guards (docs/bw1_proposal.md, "Offline guards"): report only, never a reason to discard.
(1) the 7 external new-family hands (external_hands_eval.py: same pools, start poses (fixed_start, val_start_seed, KITE noise,
    near goal), psi, scoring), corr_mm per hand for each checkpoint; guard = median over the 7 hands of (ckpt - reference)
    <= +2.0 mm. (2) held-out generated bodies come from eval_basis.py (training-log pools at x1).
    PYTHONPATH=src python scripts/decoder/benchmark/bw1_guards.py <out.json> ref=<ckpt> name=<ckpt> ...   (first = reference)
"""
import json, sys
import numpy as np
import torch
HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import external_hands_eval as X  # noqa: E402
from getkite.decoder import paths  # noqa: E402
from getkite.decoder.multifamily import fixed_start  # noqa: E402
from getkite.decoder.train_scratch import FrozenPsi, build_bank, load_config, load_pool, start_noise  # noqa: E402

out_p, items = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
B = json.loads((X.REPO / "configs/decoder/benchmark/transfer_v1_leapval105.json").read_text())
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = load_config(str(X.REPO / B["base_config"]), []); cfg["surface_sampling"] = B["surface_sampling"]
torch.manual_seed(0); noise = start_noise(cfg)
hands = [h for h in X.HANDS if (X.EXT / f"{h}_adapter" / f"{h}_eval.npz").exists()]
assert len(hands) == 7, hands
bank = build_bank({**cfg, "robots": cfg["robots"] + [X.spec(h) for h in hands]}, dev)
psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
sysm = {n: X.load_system(n, {"kind": "j1", "ckpt": paths.expand(c)}, dev, B["surface_sampling"])[0] for n, c in items}
scfg = {"success_pos_mm": X.POS_MM, "success_normal_deg": X.ANG_DEG}
R = {"reference": items[0][0], "ckpts": dict(items), "hands": hands, "corr_mm": {}}
for h in hands:
    rec = load_pool([{"kind": "kite", "robot": f"{h}_right", "npz": str(X.EXT / f"{h}_adapter" / f"{h}_eval.npz")}], bank).to(dev)
    sg = X.sg_to(fixed_start(bank, rec, cfg["val_start_seed"], **noise), dev)
    with torch.no_grad():
        z = torch.cat([psi(rec.c_pos[s:s + 256], rec.c_normal[s:s + 256], rec.c_valid[s:s + 256]) for s in range(0, len(rec), 256)])
        for n, S in sysm.items():
            o = [S.predict(bank, rec.r[b:b + 256], X.sg_index(sg, slice(b, b + 256)), z[b:b + 256]) for b in range(0, len(rec), 256)]
            o = {k: torch.cat([x[k] for x in o]) for k in ("qc", "R", "t")}
            R["corr_mm"].setdefault(n, {})[h] = float(X.score(bank, rec, rec.r, sg, o["qc"], o["R"], o["t"], scfg)["corr_mm"].float().mean())
    print(h, {n: round(R["corr_mm"][n][h], 2) for n in sysm}, flush=True)
ref = items[0][0]
R["guard"] = {n: {"median_diff_mm": float(np.median([R["corr_mm"][n][h] - R["corr_mm"][ref][h] for h in hands]))} for n in sysm if n != ref}
for n in R["guard"]:
    R["guard"][n]["pass"] = R["guard"][n]["median_diff_mm"] <= 2.0
json.dump(R, open(out_p, "w"), indent=1); print(json.dumps(R["guard"], indent=1))
