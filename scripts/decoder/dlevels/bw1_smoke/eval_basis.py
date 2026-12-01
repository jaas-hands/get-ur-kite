"""BW-1 monitoring basis and B-new reference: score fixed checkpoints with train_joint's evaluator on the BW-1 val pool and the
extra_eval pools at x1 and x3 start noise (same records, val_start_seed). Usage:
  python eval_basis.py <bw1 config.json> <out.json> name=<ckpt.pt> ...   (CF-3S wide s0-s2 = the alert basis; bnew_tail_s0 = reference)"""
import json, sys
import torch
from getkite.decoder import paths
from getkite.decoder.multifamily import fixed_start
from getkite.decoder.train_joint import J1_DEFAULTS, load_teacher
from getkite.decoder.train_scratch import FrozenPsi, build_bank, evaluate, load_config, load_pool, start_noise

cfg = J1_DEFAULTS | load_config(sys.argv[1], [])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bank = build_bank(cfg, dev); families = sorted(set(bank.family))
pools = {"val": load_pool(cfg["val"], bank).to(dev)} | {k: load_pool(v, bank).to(dev) for k, v in cfg["extra_eval"].items()}
psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev)
noise = start_noise(cfg); out = {}
for item in sys.argv[3:]:
    name, ck = item.split("=", 1)
    m = load_teacher(paths.expand(ck), dev)
    for mult in (1.0, 3.0):
        for k, rec in pools.items():
            g = fixed_start(bank, rec, cfg["val_start_seed"], **{a: b * mult for a, b in noise.items()})
            g = type(g)(**{f: getattr(g, f).to(dev) for f in g.__dataclass_fields__})
            with torch.no_grad():
                r = evaluate(m, psi, bank, rec, g, cfg, families)
            out.setdefault(name, {})[f"x{mult:g}/{k}"] = {kk: v for kk, v in r.items() if kk.split("/")[-1] in ("contact_mm", "success")}
            print(name, f"x{mult:g}", k, round(r["all/model/contact_mm"], 3), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
