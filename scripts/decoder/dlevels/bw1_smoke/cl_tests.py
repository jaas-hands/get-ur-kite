"""BW-1 part 2 tests 2-4 (docs/bw1_part2_proposal.md) on the CL-FT config's real data and base model.
  2. moved contacts == the rigidly moved goal's contacts (FK of the moved goal pose vs the same rigid motion of the original
     goal's contact points; and the moved recorded contacts keep their exact offsets to the hand);
  3. controller fractions (wrist pos / rot / fingers), the 5-degree rotation cap, stopping-phase frequencies, goal-motion std;
  4. no gradient between calls: call-2 loss has no gradient path to call-1 outputs or starts.
Usage: python cl_tests.py <cl config.json> <out.json>"""
import json, math, sys
import torch
from getkite.decoder import closed_loop_ft as clft
from getkite.decoder.get_scratch import ScratchConfig, target_residuals
from getkite.decoder.joint_contact_get import JointContactGET
from getkite.decoder.multifamily import BalancedSampler, draw_start
from getkite.decoder.spatial_bridge import SetBridgeConfig
from getkite.decoder.train_joint import J1_DEFAULTS
from getkite.decoder.train_scratch import FrozenPsi, build_bank, load_config, load_pool, residual_loss, start_noise
from getkite.decoder import paths

cfg = J1_DEFAULTS | load_config(sys.argv[1], [])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bank = build_bank(cfg, dev); train = load_pool(cfg["train"], bank).to(dev)
gen = torch.Generator().manual_seed(5)
sampler = BalancedSampler(train.to("cpu"), bank.family, seed=5)
rb = train.index(sampler.sample(4096).to(dev)); N = len(rb.r)
res = {}
# ---- 2. rigid goal motion: hand contacts at the moved goal == rigidly moved contacts
sg = draw_start(bank, rb, gen, **start_noise(cfg))
scale = torch.ones(N, device=dev)
dt, dR = clft.draw_goal_motion(N, gen, cfg, scale * 3, dev, sg.tg.dtype)   # x3 the per-call motion: a strong test
tg2, Rg2, c2, n2 = clft.move_goal(sg.tg, sg.Rg, rb.c_pos, rb.c_normal, rb.c_valid, dt, dR)
qp = bank.expand(rb.r, sg.qcg)
P0, N0 = bank.points(rb.r, *bank.fk(rb.r, qp, sg.Rg, sg.tg), rb.c_tpl)
P1, N1 = bank.points(rb.r, *bank.fk(rb.r, qp, Rg2, tg2), rb.c_tpl)
v = rb.c_valid
rig = lambda x: ((x - sg.tg[:, None]) @ dR.transpose(1, 2)) + tg2[:, None]  # noqa: E731
res["t2_fk_points_vs_rigid_max_mm"] = float(((P1 - rig(P0)).norm(dim=-1)[v]).max() * 1000)
res["t2_fk_normals_vs_rigid_max"] = float(((N1 - N0 @ dR.transpose(1, 2)).norm(dim=-1)[v]).max())
res["t2_recorded_offset_change_max_mm"] = float((((c2 - P1) - (rb.c_pos - P0) @ dR.transpose(1, 2)).norm(dim=-1)[v]).max() * 1000)
res["t2_recorded_vs_rigid_max_mm"] = float(((c2 - rig(rb.c_pos)).norm(dim=-1)[v]).max() * 1000)
res["t2_goal_motion_mm_rms_per_axis"] = float(dt.pow(2).mean().sqrt() * 1000 / 3)
res["t2_pass"] = res["t2_fk_points_vs_rigid_max_mm"] < 1e-3 and res["t2_recorded_offset_change_max_mm"] < 1e-3 and res["t2_fk_normals_vs_rigid_max"] < 1e-5
# ---- 3. controller fractions, rotation cap, phases, goal-motion std
a_p, a_r, a_f, ph = clft.draw_episode(N, gen, cfg, dev)
pred_t = sg.t1 + torch.randn(N, 3, generator=gen).to(dev) * 0.02
ang_cmd = torch.rand(N, generator=gen).to(dev) * math.radians(40)
axis = torch.nn.functional.normalize(torch.randn(N, 3, generator=gen).to(dev), dim=-1)
pred_R = sg.R1 @ clft.so3_exp(axis * ang_cmd[:, None])
cl, cu = bank.coords_of(rb.r, bank.lower[rb.r]), bank.coords_of(rb.r, bank.upper[rb.r])
pred_q = sg.qc1 + (torch.rand(sg.qc1.shape, generator=gen).to(dev) - 0.5) * 0.2 * (cu - cl)
q_n, R_n, t_n = clft.controller(bank, rb.r, sg.qc1, sg.R1, sg.t1, {"t": pred_t, "R": pred_R, "qc": pred_q}, a_p, a_r, a_f, cfg["cl_rot_cap_deg"])
fp = (t_n - sg.t1).norm(dim=-1) / (pred_t - sg.t1).norm(dim=-1)
ex = clft.so3_log(sg.R1.transpose(1, 2) @ R_n).norm(dim=-1)
want = torch.minimum(a_r * ang_cmd, torch.full_like(ang_cmd, math.radians(cfg["cl_rot_cap_deg"])))
axis_ex = torch.nn.functional.normalize(clft.so3_log(sg.R1.transpose(1, 2) @ R_n), dim=-1)
cv = bank.coord_valid[rb.r]; inside = cv & (q_n > cl + 1e-6) & (q_n < cu - 1e-6) & ((pred_q - sg.qc1).abs() > 1e-4)
ff = ((q_n - sg.qc1) / (pred_q - sg.qc1))[inside]
res |= {"t3_pos_frac_min_max": [float(fp.min()), float(fp.max())], "t3_pos_frac_vs_drawn_maxerr": float((fp - a_p).abs().max()),
        "t3_rot_exec_vs_min(a_r*cmd,5deg)_maxerr_deg": math.degrees(float((ex - want).abs().max())),
        "t3_rot_exec_max_deg": math.degrees(float(ex.max())), "t3_rot_capped_frac": float((a_r * ang_cmd > math.radians(cfg["cl_rot_cap_deg"])).float().mean()),
        "t3_rot_axis_kept_min_cos": float((axis_ex * axis).sum(-1)[ex > 1e-4].min()),
        "t3_rot_frac_uncapped_min_max": [float((ex / ang_cmd)[(a_r * ang_cmd) < math.radians(4.9)].min()), float((ex / ang_cmd)[(a_r * ang_cmd) < math.radians(4.9)].max())],
        "t3_finger_frac_min_max": [float(ff.min()), float(ff.max())],
        "t3_phase_freq_still_movestill_move": [float((ph == k).float().mean()) for k in (0, 1, 2)],
        "t3_drawn_ranges": {"pos": [float(a_p.min()), float(a_p.max())], "rot": [float(a_r.min()), float(a_r.max())], "fingers": [float(a_f.min()), float(a_f.max())]}}
sc2, sc3 = clft.phase_scale(ph, 2), clft.phase_scale(ph, 3)
res["t3_phase_scales_call2_call3"] = {n: [float(sc2[ph == k].mean()), float(sc3[ph == k].mean())] for n, k in (("still", 0), ("move_still", 1), ("move", 2))}
d1, _ = clft.draw_goal_motion(N, gen, cfg, torch.ones(N, device=dev), dev, sg.tg.dtype)
res["t3_goal_step_std_mm_per_axis"] = float(d1.std() * 1000); res["t3_goal_step_norm_mean_mm"] = float(d1.norm(dim=-1).mean() * 1000)
res["t3_pass"] = (abs(res["t3_pos_frac_vs_drawn_maxerr"]) < 1e-4 and res["t3_rot_exec_vs_min(a_r*cmd,5deg)_maxerr_deg"] < 1e-3
                  and res["t3_rot_exec_max_deg"] <= cfg["cl_rot_cap_deg"] + 1e-3 and 0.2 - 1e-4 <= res["t3_finger_frac_min_max"][0]
                  and res["t3_finger_frac_min_max"][1] <= 0.45 + 1e-4 and abs(res["t3_goal_step_std_mm_per_axis"] - 9) < 0.5)
# ---- 4. no gradient between calls (base model, real batch of 256, unrolled as in train_joint)
mc = ScratchConfig.from_dict(cfg["model"]); scfg = SetBridgeConfig(**torch.load(cfg["set_config_from"], map_location="cpu", weights_only=False)["config"])
model = JointContactGET(mc, scfg).to(dev)
model.load_state_dict(torch.load(paths.expand(cfg["init_ckpt"]), map_location=dev, weights_only=False)["model"]); model.train()
psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev)
b = rb.index(torch.arange(256, device=dev)); sgb = draw_start(bank, b, gen, **start_noise(cfg))
for x in (sgb.qc1, sgb.R1, sgb.t1): x.requires_grad_(True)
z = psi(b.c_pos, b.c_normal, b.c_valid)
o1 = model(bank, b.r, sgb.qc1, sgb.R1, sgb.t1, z)
a_p, a_r, a_f, ph = clft.draw_episode(256, gen, cfg, dev)
qc, R_, t_ = clft.controller(bank, b.r, sgb.qc1, sgb.R1, sgb.t1, {k: o1[k] for k in ("qc", "R", "t")}, a_p, a_r, a_f, 5.0)
dt, dR = clft.draw_goal_motion(256, gen, cfg, clft.phase_scale(ph, 2), dev, t_.dtype)
tg2, Rg2, c2, n2 = clft.move_goal(sgb.tg, sgb.Rg, b.c_pos, b.c_normal, b.c_valid, dt, dR)
with torch.no_grad():
    z2 = psi(c2, n2, b.c_valid)
o2 = model(bank, b.r, qc, R_, t_, z2)
tr = target_residuals(bank, b.r, qc, R_, t_, sgb.qcg, Rg2, tg2, mc)
fam = torch.tensor([sorted(set(bank.family)).index(f) for f in bank.family], device=dev)
l2, _, _ = residual_loss(o2, *tr, bank.coord_valid[b.r], fam[b.r], len(set(bank.family)))
g = torch.autograd.grad(l2, [o1["t"], o1["R"], o1["qc"], sgb.qc1, sgb.R1, sgb.t1], allow_unused=True, retain_graph=True)
gp = torch.autograd.grad(l2, [p for p in model.decoder.parameters()], allow_unused=True)
res["t4_starts_require_grad"] = [bool(x.requires_grad) for x in (qc, R_, t_, z2)]
res["t4_grad_to_call1_outputs_and_starts"] = [None if x is None else float(x.abs().max()) for x in g]
res["t4_call2_grad_reaches_params"] = any(x is not None and float(x.abs().max()) > 0 for x in gp)
res["t4_pass"] = all(x is None for x in g) and not any(res["t4_starts_require_grad"]) and res["t4_call2_grad_reaches_params"]
res["pass"] = res["t2_pass"] and res["t3_pass"] and res["t4_pass"]
json.dump(res, open(sys.argv[2], "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
