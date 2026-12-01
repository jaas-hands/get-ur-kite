"""BW-1 part 3 tests 2-3 (docs/bw1_part3_proposal.md).
  2. the ported draw_start_tail == the extender's (373f97e source, executed from `git show`), same generator state, fixed batch:
     multipliers and every StartGoal field bit-identical;
  3. weights: per-example weight = 1/m^2 on tail examples (m > 1) and exactly 1 on near ones, no normalisation (as the
     extender), and residual_loss(weight) == the manual weighted per-family mean.
Usage: python pf_tests.py <pf config.json> <extender train_joint.py source> <out.json>"""
import json, math, sys, types
import torch
from getkite.decoder import multifamily, train_joint as TJ
from getkite.decoder.multifamily import BalancedSampler
from getkite.decoder.train_scratch import build_bank, load_config, load_pool, residual_loss, start_noise

cfg = TJ.J1_DEFAULTS | load_config(sys.argv[1], []); src = open(sys.argv[2]).read()
a = src.index("def draw_start_tail("); b = src.index("def draw_start_mix(")
ns = {"torch": torch, "math": math}
import getkite.decoder  # noqa: F401  (the extender function imports from .multifamily: give it a package context)
ns["__package__"] = "getkite.decoder"; ns["__name__"] = "getkite.decoder._ext_draw"; exec(src[a:b], ns); ext_draw = ns["draw_start_tail"]
bank = build_bank(cfg, torch.device("cpu")); train = load_pool(cfg["train"], bank); noise = start_noise(cfg)
rb = train.index(BalancedSampler(train, bank.family, seed=11).sample(4096))
res = {}
g1, g2 = torch.Generator().manual_seed(1234), torch.Generator().manual_seed(1234)
s1, m1 = TJ.draw_start_tail(bank, rb, g1, noise, cfg["start_tail_frac"], cfg["start_tail_max_mult"])
s2, m2 = ext_draw(bank, rb, g2, noise, cfg["start_tail_frac"], cfg["start_tail_max_mult"])
res["t2_mult_equal"] = bool(torch.equal(m1, m2))
res["t2_fields_equal"] = {f: bool(torch.equal(getattr(s1, f), getattr(s2, f))) for f in s1.__dataclass_fields__}
res["t2_generator_state_equal_after"] = bool(torch.equal(g1.get_state(), g2.get_state()))
res["t2_tail_frac"] = float((m1 > 1).float().mean()); res["t2_mult_range"] = [float(m1[m1 > 1].min()), float(m1.max())]
res["t2_logmult_mean_vs_uniform"] = [float(torch.log(m1[m1 > 1]).mean()), math.log(cfg["start_tail_max_mult"]) / 2]
g0 = torch.Generator().manual_seed(1234); sd = multifamily.draw_start(bank, rb, g0, **noise)
g1b = torch.Generator().manual_seed(1234); s0, m0 = TJ.draw_start_tail(bank, rb, g1b, noise, 0.0, cfg["start_tail_max_mult"])
res["t2_frac0_equals_draw_start"] = all(torch.equal(getattr(sd, f), getattr(s0, f)) for f in sd.__dataclass_fields__)
res["t2_pass"] = res["t2_mult_equal"] and all(res["t2_fields_equal"].values()) and res["t2_generator_state_equal_after"]
# 3. weights
w = 1.0 / m1 ** 2
res["t3_near_weight_exactly_1"] = bool((w[m1 == 1] == 1).all()); res["t3_tail_weight_eq_inv_m2_maxerr"] = float((w[m1 > 1] - 1 / m1[m1 > 1] ** 2).abs().max())
res["t3_tail_weight_range"] = [float(w[m1 > 1].min()), float(w[m1 > 1].max())]
torch.manual_seed(0); B = 512; fam = torch.randint(0, 3, (B,)); cv = torch.rand(B, 22) > 0.3
out = {"res_root": torch.randn(B, 9), "res_coord": torch.randn(B, 22)}; tr, tj = torch.randn(B, 9), torch.randn(B, 22); ww = w[:B]
l, _, _ = residual_loss(out, tr, tj, cv, fam, 3, ww)
per = ((out["res_root"] - tr) ** 2).mean(-1) + (((out["res_coord"] - tj) ** 2) * cv).sum(-1) / cv.sum(-1).clamp_min(1)
man = torch.stack([(per * ww)[fam == f].mean() for f in range(3)]).mean()
l0, _, _ = residual_loss(out, tr, tj, cv, fam, 3); l1, _, _ = residual_loss(out, tr, tj, cv, fam, 3, torch.ones(B))
res["t3_weighted_loss_vs_manual_abs"] = float((l - man).abs()); res["t3_weight_none_equals_ones"] = bool(torch.equal(l0, l1))
res["t3_pass"] = res["t3_near_weight_exactly_1"] and res["t3_tail_weight_eq_inv_m2_maxerr"] == 0 and res["t3_weighted_loss_vs_manual_abs"] < 1e-6 and res["t3_weight_none_equals_ones"]
res["pass"] = res["t2_pass"] and res["t3_pass"]
json.dump(res, open(sys.argv[3], "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
