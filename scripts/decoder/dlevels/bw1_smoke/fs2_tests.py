"""FS v2 port tests (b), (c), (e) (docs/fs_finger_starts_proposal.md, amendment 2026-12-02 ~04:00), CPU.
  (b) on a fixed generator, our finger-start draw equals KITE's RobotModel.sample_random_q (third_party/KITE @ 1361595,
      robot_model/robot_model.py:2896, imported from the checkout at $KITE_ROOT) on the active finger joints, for every KITE
      robot of the config (Allegro / Barrett / Wuji): (b1) kite_random_unit + the bank's limits vs sample_random_q[:, 6:]
      (bit-equal; limits equal; generator state equal after); (b2) through fs2_finger_starts on a batch of that robot only
      with the mask forced on (reference: the same generator, the mask draw consumed first, then sample_random_q).
  (c) full weight: a real training run (3 steps, the FS v2 config) with train_joint.residual_loss wrapped: every call gets
      no example weight and no joint weight (= all 1), and the finger-start examples are in the logged loss (train/fs).
  (e) on the real training pool, ~100k examples (25 batches of 4096) through fs2_finger_starts: only the active finger
      coordinates of masked examples change, within the limits; t1 / R1 / qcg / tg / Rg unchanged; inactive and unmasked
      unchanged; the result equals an independent per-robot replay of the draws; masked share ~ 0.40 (|share - 0.40| < 0.01).
Usage: python fs2_tests.py <fs2 config.json> <out.json> [--only b | --skip b]
(--skip b: on a box whose training venv lacks KITE's robot_model imports (pytorch3d); (b) is then run where KITE's env is.)
"""
import copy, json, sys
from dataclasses import dataclass
from pathlib import Path
import torch
from getkite.decoder import multifamily, paths, train_joint as TJ
from getkite.decoder.multifamily import BalancedSampler
from getkite.decoder.train_scratch import build_bank, load_config, load_pool, start_noise

cfg_path, outp = sys.argv[1], Path(sys.argv[2]); only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
skip = sys.argv[sys.argv.index("--skip") + 1] if "--skip" in sys.argv else None
cfg = TJ.J1_DEFAULTS | load_config(cfg_path, [])
assert abs(float(cfg["start_fs2_frac"]) - 0.40) < 1e-12
res = {}


@dataclass
class SG:
    qc1: torch.Tensor
    R1: torch.Tensor


class RB:
    def __init__(self, r, active):
        self.r, self.active = r, active

    def __len__(self):
        return len(self.r)


# ---- (b) ----------------------------------------------------------------------------------------------------------------
kcfg = copy.deepcopy(cfg); kcfg["robots"] = [r for r in cfg["robots"] if r["kind"] == "kite"]
res["b"] = {}
if skip != "b":
    kroot = Path(paths.get("KITE_ROOT")); sys.path.insert(0, str(kroot))
    from robot_model.robot_model import RobotModel  # noqa: E402  (KITE's, from the checkout)
    kbank = build_bank(kcfg, torch.device("cpu"))
for rid, rc in enumerate(kcfg["robots"] if skip != "b" else []):
    urdf = paths.expand(rc["urdf"]); rm = RobotModel(rc["robot"], Path(urdf), torch.device("cpu"), load_surface_assets=False)
    nj = int(kbank.coord_valid[rid].sum()); r = torch.full((1,), rid)
    lo = kbank.coords_of(r, kbank.lower[r])[0, :nj]; hi = kbank.coords_of(r, kbank.upper[r])[0, :nj]
    klo, khi = (torch.tensor(x, dtype=torch.float32)[6:] for x in rm.pk_chain.get_joint_limits())
    out = {"kite_dof": int(rm.dof), "bank_coords": nj, "dof_match": int(rm.dof) == 6 + nj,
           "joint_names_match": list(rm.pk_chain.get_joint_parameter_names()[6:]) == list(kbank.descs[rid].coords) if hasattr(kbank, "descs") else None,
           "limits_equal": bool(torch.equal(lo.float(), klo) and torch.equal(hi.float(), khi))}
    n = 4096
    g1, g2 = torch.Generator().manual_seed(77 + rid), torch.Generator().manual_seed(77 + rid)
    t = TJ.kite_random_unit(n, 6 + nj, g1)[:, 6:]
    ours = lo[None].float() + t * (hi - lo)[None].float()
    ref = rm.sample_random_q(batch_size=n, generator=g2)[:, 6:]
    out["b1_bit_equal"] = bool(torch.equal(ours, ref)); out["b1_max_abs"] = float((ours - ref).abs().max())
    out["b1_generator_state_equal_after"] = bool(torch.equal(g1.get_state(), g2.get_state()))
    # (b2) through fs2_finger_starts: one robot, all active, mask forced (frac 1.0), step 5
    c2 = dict(cfg, start_fs2_frac=1.0); step = 5
    rb = RB(torch.full((n,), rid), kbank.coord_valid[torch.full((n,), rid)].clone())
    q0 = torch.zeros(n, kbank.coord_valid.shape[1]); sg = SG(q0.clone(), torch.eye(3).repeat(n, 1, 1))
    sg2, mask = TJ.fs2_finger_starts(kbank, rb, sg, c2, step, torch.device("cpu"))
    g3 = torch.Generator().manual_seed(cfg["seed"] + 3000 + step); torch.rand(n, generator=g3)
    ref2 = rm.sample_random_q(batch_size=n, generator=g3)[:, 6:]
    out["b2_mask_all"] = bool(mask.all()); out["b2_bit_equal"] = bool(torch.equal(sg2.qc1[:, :nj], ref2))
    out["b2_padding_untouched"] = bool((sg2.qc1[:, nj:] == 0).all()); out["b2_R1_untouched"] = bool(torch.equal(sg2.R1, sg.R1))
    out["pass"] = (out["dof_match"] and out["limits_equal"] and out["b1_bit_equal"] and out["b1_generator_state_equal_after"]
                   and out["b2_mask_all"] and out["b2_bit_equal"] and out["b2_padding_untouched"] and out["b2_R1_untouched"])
    res["b"][rc["robot"]] = out
res["b_pass"] = "skipped" if skip == "b" else (bool(res["b"]) and all(v["pass"] for v in res["b"].values()))

if only != "b":
    # ---- (c) full weight: wrap residual_loss in a real 3-step run --------------------------------------------------------
    calls = []
    orig = TJ.residual_loss

    def rec(*a, **k):
        w = list(a[6:8]) + [k.get("weight"), k.get("weight_j")]
        calls.append(all(x is None for x in w))
        return orig(*a, **k)
    TJ.residual_loss = rec
    run = Path(outp.parent / "c_run"); argv = sys.argv
    sys.argv = ["train_joint", "--config", cfg_path, "--set", "total_steps=3", "log_every=1", "ckpt_every=1000", "eval_every=100000", f"out_dir={run}"]
    try:
        TJ.main()
    finally:
        sys.argv = argv; TJ.residual_loss = orig
    logs = [json.loads(x) for x in open(run / "log.jsonl") if "train/loss" in x]
    res["c"] = {"residual_loss_calls": len(calls), "all_unweighted": all(calls), "rows": len(logs),
                "fs_logged": all("train/fs" in x and "train/fs_n" in x for x in logs), "fs_n": [x.get("train/fs_n") for x in logs]}
    res["c_pass"] = len(calls) >= 3 and all(calls) and res["c"]["fs_logged"] and len(logs) == 3

    # ---- (e) real pool --------------------------------------------------------------------------------------------------
    bank = build_bank(cfg, torch.device("cpu")); train = load_pool(cfg["train"], bank); noise = start_noise(cfg)
    sampler = BalancedSampler(train, bank.family, seed=11)
    F = list(multifamily.StartGoal.__dataclass_fields__)
    n = n_m = 0; bad = {"changed_unmasked": 0, "changed_inactive": 0, "outside_limits": 0, "other_fields_changed": 0, "replay_mismatch": 0}
    for st in range(25):
        rb = train.index(sampler.sample(4096))
        sg = multifamily.draw_start(bank, rb, torch.Generator().manual_seed(500 + st), **noise)
        out, mask = TJ.fs2_finger_starts(bank, rb, sg, cfg, st, torch.device("cpu"))
        cl, cu = bank.coords_of(rb.r, bank.lower[rb.r]), bank.coords_of(rb.r, bank.upper[rb.r]); act = rb.active & bank.coord_valid[rb.r]
        ch = out.qc1 != sg.qc1
        bad["changed_unmasked"] += int(ch[~mask].sum()); bad["changed_inactive"] += int(ch[~act].sum())
        bad["outside_limits"] += int(((out.qc1 < cl - 1e-6) | (out.qc1 > cu + 1e-6))[mask[:, None] & act].sum())
        bad["other_fields_changed"] += sum(int((getattr(out, f) != getattr(sg, f)).any()) for f in F if f != "qc1")
        # independent replay
        g = torch.Generator().manual_seed(cfg["seed"] + 3000 + st); m2 = torch.rand(len(rb.r), generator=g) < float(cfg["start_fs2_frac"])
        q = sg.qc1.clone()
        for rid in sorted(set(rb.r[m2].tolist())):
            idx = [i for i in range(len(rb.r)) if bool(m2[i]) and int(rb.r[i]) == rid]; nj = int(bank.coord_valid[rid].sum())
            t = TJ.kite_random_unit(len(idx), 6 + nj, g)[:, 6:]
            for k, i in enumerate(idx):
                v = cl[i, :nj] + t[k] * (cu[i, :nj] - cl[i, :nj]); q[i, :nj] = torch.where(act[i, :nj], v, q[i, :nj])
        bad["replay_mismatch"] += int((q != out.qc1).any(1).sum()) + int((m2 != mask).sum())
        n += len(rb.r); n_m += int(mask.sum())
    res["e"] = {"examples": n, "masked_share": n_m / n, **bad}
    res["e_pass"] = abs(n_m / n - 0.40) < 0.01 and all(v == 0 for v in bad.values())
res["pass"] = (res["b_pass"] is True or res["b_pass"] == "skipped") and (only == "b" or (res["c_pass"] and res["e_pass"]))
outp.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
