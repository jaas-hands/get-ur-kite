"""FS tests (b), (c), (e) (docs/fs_finger_starts_proposal.md), on the real FS config and training pool, CPU.
  (b) the ported open_fingers == Anushka's 4f74016 function (copied below from her diff, as relayed 2026-12-01 ~23:55 UTC):
      same generator state and batch -> every StartGoal field, the opened / active masks and the generator state after are
      bit-identical (frac 0.30 and the training key values);
  (c) the joint weight acts on the finger-joint term only: residual_loss(weight_j) == the manual per-family mean of
      lr + lj * w; weight_j None == ones; the root term is not weighted; fs_finger_starts' w_j == 1 off the finger-start
      mask and == 1 / m (m recomputed independently from her definition) on it;
  (e) the symmetric rule: displacement ranges, sign convention (toward / away from the flat hand), clamping, joints at the
      flat value and inactive joints untouched, wrist / goal untouched, shares (0.30 finger starts, half symmetric) on
      ~100k examples, never both rules on one example.
Usage: python fs_tests.py <fs config.json> <out.json>"""
import json, sys
import torch
from getkite.decoder import multifamily, train_joint as TJ
from getkite.decoder.multifamily import BalancedSampler
from getkite.decoder.train_scratch import build_bank, load_config, load_pool, residual_loss, start_noise


# ---- Anushka's 4f74016 open_fingers, verbatim from her diff (reference for test b) -------------------------------------
def her_open_fingers(bank, rec, sg, gen, frac, fmax, flat_prob):
    dev, N = sg.qc1.device, len(rec)
    r = rec.r
    cl, cu = bank.coords_of(r, bank.lower[r]), bank.coords_of(r, bank.upper[r])
    act = rec.active & bank.coord_valid[r]
    opened = (torch.rand(N, generator=gen) < frac).to(dev)
    f = (torch.rand(N, generator=gen) * fmax).to(dev)
    flat = (torch.rand(N, generator=gen) < flat_prob).to(dev)
    u = torch.rand(sg.qc1.shape, generator=gen).to(dev)
    target = torch.where(flat[:, None], torch.zeros_like(sg.qc1).clamp(cl, cu), cl + u * (cu - cl))
    q1 = sg.qc1 + f[:, None] * (target - sg.qc1)
    q1 = torch.where(act & opened[:, None], torch.minimum(torch.maximum(q1, cl), cu), sg.qc1)
    sg = type(sg)(**{**{k: getattr(sg, k) for k in sg.__dataclass_fields__}, "qc1": q1})
    return sg, opened, act
# ------------------------------------------------------------------------------------------------------------------------


cfg = TJ.J1_DEFAULTS | load_config(sys.argv[1], [])
assert cfg["start_open_frac"] == 0.30 and cfg["start_open_sym_share"] == 0.5
bank = build_bank(cfg, torch.device("cpu")); train = load_pool(cfg["train"], bank); noise = start_noise(cfg)
sampler = BalancedSampler(train, bank.family, seed=11)
rb = train.index(sampler.sample(4096))
sg0 = multifamily.draw_start(bank, rb, torch.Generator().manual_seed(5), **noise)
F = list(sg0.__dataclass_fields__)
res = {}

# (b)
g1, g2 = torch.Generator().manual_seed(1234), torch.Generator().manual_seed(1234)
a = TJ.open_fingers(bank, rb, sg0, g1, cfg["start_open_frac"], cfg["start_open_max"], cfg["start_open_flat_prob"])
b = her_open_fingers(bank, rb, sg0, g2, cfg["start_open_frac"], cfg["start_open_max"], cfg["start_open_flat_prob"])
res["b_fields_equal"] = {f: bool(torch.equal(getattr(a[0], f), getattr(b[0], f))) for f in F}
res["b_masks_equal"] = bool(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
res["b_generator_state_equal_after"] = bool(torch.equal(g1.get_state(), g2.get_state()))
res["b_opened_share"] = float(a[1].float().mean())
res["b_pass"] = all(res["b_fields_equal"].values()) and res["b_masks_equal"] and res["b_generator_state_equal_after"]

# (c)
torch.manual_seed(0); B = 512; fam = torch.randint(0, 3, (B,)); cv = torch.rand(B, 22) > 0.3
out = {"res_root": torch.randn(B, 9), "res_coord": torch.randn(B, 22)}; tr, tj = torch.randn(B, 9), torch.randn(B, 22)
wj = torch.rand(B) + 0.2; we = torch.rand(B) + 0.5
lr_ = ((out["res_root"] - tr) ** 2).mean(-1); lj_ = (((out["res_coord"] - tj) ** 2) * cv).sum(-1) / cv.sum(-1).clamp_min(1)
fm = lambda per: torch.stack([per[fam == f].mean() for f in range(3)]).mean()  # noqa: E731
l1, r1, j1 = residual_loss(out, tr, tj, cv, fam, 3, None, wj)
l2, _, _ = residual_loss(out, tr, tj, cv, fam, 3, we, wj)
l3, _, _ = residual_loss(out, tr, tj, cv, fam, 3); l4, _, _ = residual_loss(out, tr, tj, cv, fam, 3, None, torch.ones(B))
res["c_weight_j_vs_manual_abs"] = float((l1 - fm(lr_ + lj_ * wj)).abs())
res["c_weight_and_weight_j_vs_manual_abs"] = float((l2 - fm((lr_ + lj_ * wj) * we)).abs())
res["c_weight_j_none_equals_ones"] = bool(torch.equal(l3, l4))
res["c_returned_terms_unweighted"] = bool(torch.allclose(r1, lr_) and torch.allclose(j1, lj_))
step = 7
sgf, opened, sym, w_j = TJ.fs_finger_starts(bank, rb, sg0, cfg, noise, step, torch.device("cpu"))
cl, cu = bank.coords_of(rb.r, bank.lower[rb.r]), bank.coords_of(rb.r, bank.upper[rb.r])
act = rb.active & bank.coord_valid[rb.r]
crng = bank.coords_of(rb.r, bank.range[rb.r]).clamp_min(1e-6)
m_ind = torch.sqrt(((((sgf.qc1 - sgf.qcg) / (noise["joint_frac"] * crng)) ** 2) * act).sum(1) / act.sum(1).clamp_min(1)).clamp_min(1.0)
res["c_w_j_off_mask_exactly_1"] = bool((w_j[~opened] == 1).all())
res["c_w_j_on_mask_vs_1_over_m_maxabs"] = float((w_j[opened] - 1 / m_ind[opened]).abs().max())
res["c_w_j_on_mask_range"] = [float(w_j[opened].min()), float(w_j[opened].max())]
res["c_pass"] = (res["c_weight_j_vs_manual_abs"] < 1e-6 and res["c_weight_and_weight_j_vs_manual_abs"] < 1e-6 and res["c_weight_j_none_equals_ones"]
                 and res["c_returned_terms_unweighted"] and res["c_w_j_off_mask_exactly_1"] and res["c_w_j_on_mask_vs_1_over_m_maxabs"] < 1e-6)

# (e) symmetric rule, direct
lo, hi = cfg["start_open_sym_lo"], cfg["start_open_sym_hi"]
q1 = sg0.qc1
qn, d = TJ.draw_finger_sym(bank, rb, q1, torch.Generator().manual_seed(99), lo, hi)
flat = torch.zeros_like(q1).clamp(cl, cu); diff = flat - q1
s = torch.where(diff.abs() < 1e-6, torch.zeros_like(diff), torch.sign(diff))
unclamped = act & (qn > cl + 1e-7) & (qn < cu - 1e-7) & (s != 0)
dn = (qn - q1) / ((cu - cl) * s.where(s != 0, torch.ones_like(s)))
res["e_d_range"] = [float(d[act].min()), float(d[act].max())]
res["e_d_in_bounds"] = bool(((d[act] >= lo) & (d[act] <= hi)).all())
res["e_unclamped_displacement_equals_d_maxabs"] = float((dn[unclamped] - d[unclamped]).abs().max())
res["e_within_limits"] = bool(((qn >= cl - 1e-7) & (qn <= cu + 1e-7))[act].all())
mv = (qn - q1) * s  # > 0: moved in the flat direction (may pass the flat value: only the joint limits clamp)
res["e_positive_d_moves_toward_flat"] = bool(((mv >= -1e-7) | ~act | (d <= 0)).all())
res["e_negative_d_moves_away_from_flat"] = bool(((mv <= 1e-7) | ~act | (d >= 0)).all())
res["e_flat_joints_untouched"] = bool(torch.equal(qn[(s == 0) & act], q1[(s == 0) & act]))
res["e_inactive_untouched"] = bool(torch.equal(qn[~act], q1[~act]))
# shares and "never both", over ~100k examples (25 batches of 4096), through fs_finger_starts
n = n_open = n_sym = 0; both_bad = 0; wrist_goal_changed = 0; inactive_changed = 0
for st in range(25):
    rbs = train.index(sampler.sample(4096))
    sgs = multifamily.draw_start(bank, rbs, torch.Generator().manual_seed(100 + st), **noise)
    out_sg, op, sy, _ = TJ.fs_finger_starts(bank, rbs, sgs, cfg, noise, st, torch.device("cpu"))
    # recompute both candidates with the same generator sequence to check which rule each example got
    g = torch.Generator().manual_seed(cfg["seed"] + 3000 + st)
    her, op2, act2 = TJ.open_fingers(bank, rbs, sgs, g, cfg["start_open_frac"], cfg["start_open_max"], cfg["start_open_flat_prob"])
    sy2 = (torch.rand(len(rbs.r), generator=g) < cfg["start_open_sym_share"]) & op2
    qs, _ = TJ.draw_finger_sym(bank, rbs, sgs.qc1, g, lo, hi)
    expect = torch.where(sy2[:, None], qs, her.qc1)
    both_bad += int((~torch.isclose(out_sg.qc1, expect, atol=0, rtol=0)).any(1).sum())
    wrist_goal_changed += sum(int((getattr(out_sg, f) != getattr(sgs, f)).any()) for f in F if f != "qc1")
    inactive_changed += int((out_sg.qc1 != sgs.qc1)[~act2].sum())
    n += len(op); n_open += int(op.sum()); n_sym += int(sy.sum())
res["e_examples"] = n; res["e_finger_start_share"] = n_open / n; res["e_sym_share_of_finger_starts"] = n_sym / max(1, n_open)
res["e_examples_not_matching_their_one_rule"] = both_bad; res["e_wrist_goal_fields_changed"] = wrist_goal_changed
res["e_inactive_joints_changed"] = inactive_changed
res["e_pass"] = (res["e_d_in_bounds"] and res["e_unclamped_displacement_equals_d_maxabs"] < 1e-5 and res["e_within_limits"]
                 and res["e_positive_d_moves_toward_flat"] and res["e_negative_d_moves_away_from_flat"] and res["e_flat_joints_untouched"]
                 and res["e_inactive_untouched"] and abs(res["e_finger_start_share"] - 0.30) < 0.01
                 and abs(res["e_sym_share_of_finger_starts"] - 0.5) < 0.01 and both_bad == 0 and wrist_goal_changed == 0 and inactive_changed == 0)
res["pass"] = res["b_pass"] and res["c_pass"] and res["e_pass"]
json.dump(res, open(sys.argv[2], "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
