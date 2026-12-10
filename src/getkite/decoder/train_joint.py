"""Train J1 (JointContactGET): frozen psi -> world contact-set predictor -> exact wrist transform -> GET motion decoder.

    python -m getkite.decoder.train_joint --config configs/decoder/scratch/j1_joint50k_hf.json [--set k=v ...] [--checks_only]

Same data, seed, start sampling, motion loss, budget and decoder optimiser settings as the corrected raw-contact
decoder (c3_raw50k_cf8_10x_wrist_hf). Contact predictor: architecture/config of the reference world-frame translator
(set_bridge_zworld_c3_20k_b), random init, its optimiser settings (lr 1e-3, clip 1.0) in a separate param group.
Loss = motion residual loss + contact_weight * contact set loss (world-frame labels from the training contacts;
supervision only, never an input). Normal jitter is applied to psi's input only (deployment: psi sees the request).
Before training, gradient/packing checks run and are written to out_dir/checks.json (training aborts on failure).
Checkpoint selection: val macro success, then macro contact error (as the reference decoder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

from .get_scratch import ScratchConfig, target_residuals
from .joint_contact_get import JointContactGET, pack_contacts
from .multifamily import BalancedSampler, draw_start, fixed_start
from .spatial_bridge import SetBridgeConfig, contact_set_label
from .train_scratch import (FrozenPsi, RawContacts, build_bank, evaluate, git_state, jitter_normals, load_config,
                            load_pool, residual_loss, sha16, start_noise)

J1_DEFAULTS = dict(contact_weight=1.0, contacts_lr=1e-3, contacts_grad_clip=1.0, contacts_weight_decay=1e-4,
                   base_frame_aug=None, canonical_frame=False, canonical_jitter=None, canonical_origin=False,
                   distill_teachers=None, distill_alpha=0.5, distill_matched=False, distill_groups=None, distill_default=None,
                   distill_record_groups=None, start_wide_frac=0.0, start_wide_scale=1.0, ema_decay=None,
                   snapshot_steps=None, monitor_wide=False,
                   # BW-1 part 2 CL-FT (docs/bw1_part2_proposal.md), all inert by default (cl_unroll_k=1, init_ckpt=None)
                   init_ckpt=None, cl_unroll_k=1, cl_unroll_frac=0.5, cl_ctrl_pos=(0.50, 0.75), cl_ctrl_rot=(0.15, 0.35),
                   cl_rot_cap_deg=5.0, cl_ctrl_fingers=(0.20, 0.45), cl_goal_xyz_mm=9.0, cl_goal_rot_deg=3.0,
                   cl_phase_probs=(0.3, 0.2, 0.5), cl_weight=1.0,
                   # BW-1 part 3 PF (docs/bw1_part3_proposal.md): CF-3h tail starts ported from extender (ba7bafe, 07952d5)
                   start_tail_frac=None, start_tail_max_mult=8.0, start_tail_weight="inv_mult2",
                   # FS finger starts (docs/fs_finger_starts_proposal.md), off by default (start_open_frac 0 -> no draw).
                   # Her keys and defaults verbatim from Anushka's 4f74016; ours: the symmetric half of the finger-start mask.
                   start_open_frac=0.0, start_open_max=0.5, start_open_flat_prob=0.5, start_open_weight="inv_mult",
                   start_open_sym_share=0.0, start_open_sym_lo=-0.10, start_open_sym_hi=0.25,
                   # FS v2 (docs/fs_finger_starts_proposal.md, amendment ~04:00): KITE sample_random_q finger starts on
                   # start_fs2_frac of the examples, full weight; 0 = off (no draw). Supersedes the v1 keys above.
                   start_fs2_frac=0.0,
                   # RT-CL (docs/rt_cl_plan.md): near-grasp starts, unroll on exactly those, per-call weights, fixed-point term.
                   # All off by default (near_frac 0, cl_on_near False, cl_weights None, fp_frac 0).
                   near_frac=0.0, near_finger_max=0.5, near_xyz_m=0.02, near_rot_deg=5.0, near_mix=(0.4, 0.3, 0.3),
                   cl_on_near=False, cl_weights=None, fp_frac=0.0, fp_weight=0.5)


def draw_near(bank, rb, sg, gen, cfg, dev):
    """RT-CL near-grasp starts (docs/rt_cl_plan.md) on a near_frac share of the batch, from the goal itself: fingers only,
    wrist only, or both (near_mix). Fingers: active joints move u ~ U(0, near_finger_max) of the way from the goal toward
    the farther joint limit (the opening side for a grasp goal). Wrist: a translation of U(0, near_xyz_m) in a uniform
    random direction and a rotation of U(0, near_rot_deg) about a uniform random axis through the wrist (world frame).
    The other parts start exactly at the goal. Own generator; returns the updated StartGoal and the near mask."""
    N = len(rb.r)
    near = (torch.rand(N, generator=gen) < float(cfg["near_frac"])).to(dev)
    p = torch.rand(N, generator=gen)
    m0, m1, _ = cfg["near_mix"]
    do_f = ((p < m0) | (p >= m0 + m1)).to(dev) & near
    do_w = (p >= m0).to(dev) & near
    r = rb.r
    cl, cu = bank.coords_of(r, bank.lower[r]), bank.coords_of(r, bank.upper[r])
    act = rb.active & bank.coord_valid[r]
    far = torch.where((cu - sg.qcg).abs() >= (sg.qcg - cl).abs(), cu, cl)
    u = (torch.rand(N, generator=gen) * float(cfg["near_finger_max"])).to(dev)
    qf = torch.minimum(torch.maximum(sg.qcg + u[:, None] * (far - sg.qcg), cl), cu)
    qf = torch.where(act & do_f[:, None], qf, sg.qcg)
    d = torch.randn(N, 3, generator=gen)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-9) * (torch.rand(N, 1, generator=gen) * float(cfg["near_xyz_m"]))
    ax = torch.randn(N, 3, generator=gen)
    ax = ax / ax.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    ang = torch.rand(N, generator=gen) * math.radians(float(cfg["near_rot_deg"]))
    from .rotations import axis_angle_matrix
    dR = axis_angle_matrix(ax, ang).to(dev, sg.Rg.dtype)
    tw = torch.where(do_w[:, None], sg.tg + d.to(dev, sg.tg.dtype), sg.tg)
    Rw = torch.where(do_w[:, None, None], dR @ sg.Rg, sg.Rg)
    nf = near[:, None]
    sg = type(sg)(qc1=torch.where(nf, qf, sg.qc1), t1=torch.where(nf, tw, sg.t1), R1=torch.where(near[:, None, None], Rw, sg.R1),
                  qcg=sg.qcg, tg=sg.tg, Rg=sg.Rg)
    return sg, near


# Verbatim from Anushka's 4f74016 (as relayed 2026-12-01 ~23:55 UTC); FS draws it from its own generator (see the loop).
def open_fingers(bank, rec, sg, gen, frac, fmax, flat_prob):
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


def draw_finger_sym(bank, rec, q1, gen, lo, hi):
    """FS symmetric finger starts (ours; docs/fs_finger_starts_proposal.md): per active joint j (rec.active & valid, as
    open_fingers), independently, d_j ~ U[lo, hi]; s_j = sign(q_flat_j - q1_j), q_flat = 0 clamped to the limits (s_j = 0
    when |q_flat_j - q1_j| < 1e-6); q1_j <- clamp(q1_j + s_j d_j (upper_j - lower_j)). q1 = the start as drawn before the
    finger start. -> (new q1 for every example, d (B, J); inactive joints keep q1 and d = 0)."""
    r = rec.r
    cl, cu = bank.coords_of(r, bank.lower[r]), bank.coords_of(r, bank.upper[r])
    act = rec.active & bank.coord_valid[r]
    d = (lo + (hi - lo) * torch.rand(q1.shape, generator=gen)).to(q1)
    diff = torch.zeros_like(q1).clamp(cl, cu) - q1
    s = torch.where(diff.abs() < 1e-6, torch.zeros_like(diff), torch.sign(diff))
    new = torch.where(act, torch.minimum(torch.maximum(q1 + s * d * (cu - cl), cl), cu), q1)
    return new, torch.where(act, d, torch.zeros_like(d))


def fs_finger_starts(bank, rb, sg, cfg, noise, step, dev):
    """FS finger starts for one batch (docs/fs_finger_starts_proposal.md): one mask at start_open_frac drawn by Anushka's
    open_fingers (4f74016), a further draw sends start_open_sym_share of it to the symmetric rule instead (from the start
    as drawn before the finger start), then her joint weight on the final finger starts (m = RMS offset from the goal in
    joint_frac x range units over the active joints, >= 1; 1/m or 1/m^2; 1 on other examples). All draws from a generator
    seeded seed + 3000 + step. -> (StartGoal, finger-start mask, symmetric mask or None, w_j or None)."""
    fgen = torch.Generator().manual_seed(cfg["seed"] + 3000 + step)
    q1_pre = sg.qc1
    sg, opened, act = open_fingers(bank, rb, sg, fgen, float(cfg["start_open_frac"]), float(cfg["start_open_max"]),
                                   float(cfg["start_open_flat_prob"]))
    sym = None
    if float(cfg.get("start_open_sym_share") or 0.0) > 0:  # split the one finger-start mask: this share gets the symmetric start
        sym = (torch.rand(len(rb.r), generator=fgen) < float(cfg["start_open_sym_share"])).to(dev) & opened
        q_sym, _ = draw_finger_sym(bank, rb, q1_pre, fgen, float(cfg["start_open_sym_lo"]), float(cfg["start_open_sym_hi"]))
        sg = type(sg)(**{**{k: getattr(sg, k) for k in sg.__dataclass_fields__}, "qc1": torch.where(sym[:, None], q_sym, sg.qc1)})
    w_j = None
    if cfg["start_open_weight"] != "none":  # as 4f74016 (her m), on the final finger start of both halves
        crng = bank.coords_of(rb.r, bank.range[rb.r]).clamp_min(1e-6)
        dj = ((sg.qc1 - sg.qcg) / (noise["joint_frac"] * crng)) * act
        mj = (dj.pow(2).sum(1) / act.sum(1).clamp_min(1)).sqrt().clamp_min(1.0)
        w_j = torch.where(opened, 1.0 / mj ** (2 if cfg["start_open_weight"] == "inv_mult2" else 1), torch.ones_like(mj))
    return sg, opened, sym, w_j


def kite_random_unit(n, dof, gen):
    """The unit-interval draw of KITE's RobotModel.sample_random_q (third_party/KITE @ 1361595, robot_model/robot_model.py:2896),
    same draws in the same order: u (n x dof), mode (n x 1), the correlated draw (n x 1), extreme_choice (n x 1). All limits
    finite (KITE's B / W / A models: virtual joints +-2 / +-10 m, +-pi / +-2pi; our robots' joint limits), so KITE's trailing
    U[-pi, pi] draw for non-finite limits never happens. -> t (n x dof) in [0, 1]; q = lower + t (upper - lower)."""
    u = torch.rand((n, dof), generator=gen)
    mode = torch.rand((n, 1), generator=gen)
    correlated = 0.75 * torch.rand((n, 1), generator=gen) + 0.25 * u
    extreme_choice = torch.randint(0, 2, (n, 1), generator=gen).bool()
    extreme = torch.where(extreme_choice, u.pow(2.5), 1.0 - u.pow(2.5))
    center = 0.5 + 0.5 * (2.0 * u - 1.0).pow(3)
    return torch.where(mode < 0.25, u, torch.where(mode < 0.55, correlated, torch.where(mode < 0.80, extreme, center))).clamp(0.0, 1.0)


def fs2_finger_starts(bank, rb, sg, cfg, step, dev):
    """FS v2 finger starts for one batch (docs/fs_finger_starts_proposal.md, amendment ~04:00): generator seed + 3000 + step;
    one per-example mask U[0,1] < start_fs2_frac; then per robot id in ascending order, that robot's masked examples (batch
    order) get KITE's sample_random_q draw with dof = 6 virtual + its n finger coordinates (kite_random_unit); the finger part
    t[:, 6:] gives q = lower + t (upper - lower) (the coordinates' limits, float32 as KITE's), written to the ACTIVE finger
    coordinates of the start only (rec.active & coord_valid). Wrist, goal, inactive joints, unmasked examples unchanged.
    -> (StartGoal, mask)."""
    gen = torch.Generator().manual_seed(cfg["seed"] + 3000 + step)
    r = rb.r; N = len(r)
    mask = (torch.rand(N, generator=gen) < float(cfg["start_fs2_frac"])).to(dev)
    cl, cu = bank.coords_of(r, bank.lower[r]), bank.coords_of(r, bank.upper[r])
    act = rb.active & bank.coord_valid[r]
    q1 = sg.qc1.clone()
    for rid in torch.unique(r[mask]).tolist():  # ascending
        idx = (mask & (r == rid)).nonzero().squeeze(1)
        nj = int(bank.coord_valid[rid].sum())
        assert bool(bank.coord_valid[rid][:nj].all()), "FS v2: valid coordinates must be a prefix"
        t = kite_random_unit(len(idx), 6 + nj, gen)[:, 6:].to(q1)
        lo, hi = cl[idx, :nj], cu[idx, :nj]
        assert bool(torch.isfinite(lo).all() and torch.isfinite(hi).all()), "FS v2: non-finite finger limits"
        q = lo + t * (hi - lo)
        q1[idx, :nj] = torch.where(act[idx, :nj], q, q1[idx, :nj])
    sg = type(sg)(**{**{k: getattr(sg, k) for k in sg.__dataclass_fields__}, "qc1": q1})
    return sg, mask


# Ported verbatim from extender-getting-kite-universal (373f97e; introduced in ba7bafe) for BW-1 part 3.
def draw_start_tail(bank, rb, gen, noise, frac, max_mult):
    """Tail-start fine-tune (docs/cf3h_tail_finetune.md): per TRAINING example the start is drawn with KITE's noise (prob
    1 - frac) or with every noise scale multiplied by m ~ log-uniform[1, max_mult] (prob frac), one m per example. Same draw
    order as multifamily.draw_start, so frac=0 reproduces draw_start exactly for the same generator; the tail mask and the
    scales use further draws of the same generator. -> (StartGoal, per-example mult (B,), 1 = KITE noise)."""
    from .multifamily import J_MAX, StartGoal, euler_xyz_to_matrix
    rec = rb
    dev, N = rec.t2.device, len(rec)
    rnd = lambda *s: torch.randn(*s, generator=gen, device="cpu").to(dev)  # noqa: E731
    n_t, n_e, n_q = rnd(N, 3), rnd(N, 3), rnd(N, J_MAX)
    tail = torch.rand(N, generator=gen) < frac
    m = torch.where(tail, torch.exp(torch.rand(N, generator=gen) * math.log(max_mult)), torch.ones(N)).to(dev)
    t1 = rec.t2 + n_t * noise["xyz_std"] * m[:, None]
    e = rec.e2 + n_e * math.radians(noise["rot_std_deg"]) * m[:, None]
    e = torch.remainder(e + math.pi, 2 * math.pi) - math.pi
    R1 = euler_xyz_to_matrix(e)
    r = rec.r
    cl, cu = bank.coords_of(r, bank.lower[r]), bank.coords_of(r, bank.upper[r])
    cv = bank.coord_valid[r]
    q1 = rec.qc2 + n_q * noise["joint_frac"] * (cu - cl) * m[:, None]
    q1 = torch.where(cv, torch.minimum(torch.maximum(q1, cl), cu), 0.0)
    qg = torch.where(rec.active & cv, rec.qc2, q1)
    return StartGoal(q1, t1, R1, qg, rec.t2, rec.R2), m


def load_teacher(path, dev):
    """A frozen J1 checkpoint as a distillation teacher (as transfer_benchmark.load_system: fp32, eval; CF checkpoints wrapped in
    CanonicalFrame so the teacher predicts in the native frame)."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    assert ck["kind"] == "joint_contact_get" and ck["config"].get("surface_sampling") == "hand_frame"
    m = JointContactGET(ScratchConfig.from_dict(ck["model_config"]), SetBridgeConfig(**ck["set_config"])).to(dev)
    m.load_state_dict(ck["model"]); m.decoder.amp = False
    m.eval().requires_grad_(False)
    if ck["config"].get("canonical_frame"):
        from .canonical import CanonicalFrame
        m = CanonicalFrame(m, origin=bool(ck["config"].get("canonical_origin"))).eval()
    return m


def chordal_mean(Rs, w=None):
    """Chordal L2 mean of rotations; w (optional, len(Rs) x B) = per-example weights (CF-3f matched teachers)."""
    S = sum(Rs) if w is None else sum(wi[:, None, None] * Ri for wi, Ri in zip(w, Rs))
    U, _, Vt = torch.linalg.svd(S)
    d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return U @ D @ Vt


@torch.no_grad()
def teacher_pose(teachers, bank, r, sg, z, match=None):
    """CF-3d (docs/cf3_distillation_proposal.md): ensemble teacher pose in the NATIVE frame for native start sg: mean joint
    coordinates, mean translation, chordal-mean rotation (as scripts/decoder/benchmark/seed_ensemble_eval.py).
    match (n_teachers x n_robots bool, CF-3f matched teachers): per example, average only the teachers whose training set
    contained that example's robot (every robot has >= 1; see teacher_match)."""
    outs = [T(bank, r, sg.qc1, sg.R1, sg.t1, z) for T in teachers]
    if match is not None:
        w = match[:, r].to(outs[0]["t"].dtype)  # T x B
        w = w / w.sum(0, keepdim=True)
        return (sum(wi[:, None] * o["qc"] for wi, o in zip(w, outs)), chordal_mean([o["R"] for o in outs], w),
                sum(wi[:, None] * o["t"] for wi, o in zip(w, outs)))
    return (sum(o["qc"] for o in outs) / len(outs), chordal_mean([o["R"] for o in outs]), sum(o["t"] for o in outs) / len(outs))


def teacher_match(teacher_paths, bank, dev):
    """CF-3f matched teachers: (n_teachers x n_robots) bool, True where the robot is in that teacher checkpoint's training set
    (kite entries by robot name, LEAP / generated-body entries by the npz's hand_id). Robots no teacher trained on (e.g.
    evaluation-only robots) get all teachers, as before."""
    from . import paths as _paths
    M = torch.zeros(len(teacher_paths), len(bank.names), dtype=torch.bool)
    for i, p in enumerate(teacher_paths):
        ck = torch.load(_paths.expand(p), map_location="cpu", weights_only=False)
        for t in ck["config"]["train"]:
            name = t["robot"] if t["kind"] == "kite" else str(np.load(_paths.expand(t["npz"]))["hand_id"])
            if name in bank.index:
                M[i, bank.index[name]] = True
    M[:, ~M.any(0)] = True
    return M.to(dev)


def teacher_groups(cfg, bank, dev):
    """CF-3g split-trained teachers (docs/cf3g_split_teachers.md): (n_teachers x n_robots) bool from the config's explicit table.
    distill_default = teacher indices for every robot not in a group; distill_groups = [{"teachers": [...], "npz": [...],
    "robot": [...]}] (LEAP / generated-body entries by the npz's hand_id, kite entries by robot name). A robot is in at most one
    group; every listed robot must be in the bank."""
    from . import paths as _paths
    T = len(cfg["distill_teachers"])
    M = torch.zeros(T, len(bank.names), dtype=torch.bool)
    d = cfg["distill_default"]
    assert d and all(0 <= i < T for i in d), "distill_groups needs distill_default"
    M[d, :] = True
    seen = set()
    for g in cfg.get("distill_groups") or []:
        assert g["teachers"] and all(0 <= i < T for i in g["teachers"]), g.get("name")
        names = [str(np.load(_paths.expand(n))["hand_id"]) for n in g.get("npz", [])] + list(g.get("robot", []))
        for n in names:
            assert n in bank.index, (g.get("name"), n)
            assert n not in seen, f"robot {n} in two distill groups"
            seen.add(n)
            j = bank.index[n]
            M[:, j] = False
            M[g["teachers"], j] = True
    return M.to(dev)


def record_teacher_mask(cfg, train, M):
    """CF-3g (docs/cf3g_split_teachers.md): (n_train_records x n_teachers) bool. Starts from the per-robot table M[:, r]; then
    distill_record_groups = [{"teachers": [...], "npz": [...], "rows": [a, b]}] overrides the records of those files whose row
    index IN THE FILE lies in [a, b). Record offsets follow cfg["train"] order exactly as load_pool concatenates them."""
    from . import paths as _paths
    W = M[:, train.r.to(M.device)].T.clone()
    groups = cfg.get("distill_record_groups") or []
    if not groups:
        return W
    T = W.shape[1]
    want = {}
    for g in groups:
        assert g["teachers"] and all(0 <= i < T for i in g["teachers"]), g.get("name")
        a, b = g["rows"]
        for n in g["npz"]:
            key = str(Path(_paths.expand(n)).resolve())
            assert key not in want, f"{n} in two record groups"
            want[key] = (a, b, g["teachers"])
    off, hit = 0, 0
    for sp in cfg["train"]:
        z = np.load(_paths.expand(sp["npz"]))
        nfile = len(z["q2_t"] if sp["kind"] == "kite" else z["k"])
        rows = range(*slice(*sp["rows"]).indices(nfile)) if "rows" in sp else range(nfile)
        key = str(Path(_paths.expand(sp["npz"])).resolve())
        if key in want:
            a, b, tix = want.pop(key)
            for k, row in enumerate(rows):
                if a <= row < b:
                    W[off + k] = False
                    W[off + k, tix] = True
                    hit += 1
        off += len(rows)
    assert off == len(train.r), (off, len(train.r))
    assert not want, f"record-group files not in train: {list(want)[:3]}"
    assert bool(W.any(1).all())
    return W


@torch.no_grad()
def teacher_pose_sparse(teachers, bank, r, sg, z, assign, wmask=None):
    """As teacher_pose(match=assign), but each teacher runs only on the examples it is assigned to (same result; cost scales with
    the assigned examples, not n_teachers x batch). Teachers have no cross-example operations (checked in cf3g_checks.py)."""
    w = (assign[:, r] if wmask is None else wmask.T).to(sg.t1.dtype)  # T x B
    w = w / w.sum(0, keepdim=True)
    B = len(r)
    qc = R = t = None
    Rs = []
    for i, T in enumerate(teachers):
        idx = torch.nonzero(w[i] > 0).squeeze(-1)
        Ri = torch.zeros(B, 3, 3, dtype=sg.t1.dtype, device=sg.t1.device)
        if len(idx):
            o = T(bank, r[idx], sg.qc1[idx], sg.R1[idx], sg.t1[idx], z[idx])
            if qc is None:
                qc = torch.zeros(B, *o["qc"].shape[1:], dtype=o["qc"].dtype, device=o["qc"].device)
                t = torch.zeros(B, 3, dtype=o["t"].dtype, device=o["t"].device)
            qc[idx] += w[i, idx, None] * o["qc"]
            t[idx] += w[i, idx, None] * o["t"]
            Ri[idx] = o["R"]
        Rs.append(Ri)
    return qc, chordal_mean(Rs, w), t


def distill_targets(teachers, bank, bank_tr, r, r_tr, sg_nat, sg_tr, Qb, z, mc, match=None, assign=None, wmask=None):
    """Normalised residual targets (root, joints) toward the teacher pose, in the training frame: the teacher's goal rotation gets
    the same relabelling as the ground-truth goal (R -> R Q_b; translation unchanged, native origin)."""
    if assign is not None:
        qT, RT, tT = teacher_pose_sparse(teachers, bank, r, sg_nat, z, assign, wmask)
    else:
        qT, RT, tT = teacher_pose(teachers, bank, r, sg_nat, z, match)
    if Qb is not None:
        RT = RT @ Qb
    return target_residuals(bank_tr, r_tr, sg_tr.qc1, sg_tr.R1, sg_tr.t1, qT, RT, tT, mc)


def frame_aug_bank(bank, k, seed, dev):
    """W2-b base-frame augmentation (docs/w2_wrist_frame_proposal.md). A bank holding every robot under k fixed base-frame
    rotations: block 0 = the identity (the original robots, same indices), blocks 1..k-1 = uniform SO(3) draws (seeded).
    Training remaps an example of robot r to r + b * n_robots and its start / goal wrist rotations R -> R Q_b."""
    from scipy.spatial.transform import Rotation
    from .robots import RobotBank, relabel_base
    Qs = [np.eye(3)] + list(Rotation.random(k - 1, random_state=seed).as_matrix())
    descs = [relabel_base(d, Q) if b else d for b, Q in enumerate(Qs) for d in bank.descs]
    big = RobotBank(descs, device=dev, surface_sampling=bank.surface_sampling)
    assert torch.equal(big.surf_idx[: len(bank.descs)], bank.surf_idx)
    return big, torch.as_tensor(np.stack(Qs), dtype=torch.float32, device=dev)


def canonical_jitter_bank(bank_c, k, max_deg, seed, dev):
    """CF-J (docs/cf_frame_jitter_proposal.md). The canonical bank under k fixed small frame rotations J_b: block 0 = the
    identity (the canonical robots, same indices), blocks 1..k-1 = a rotation about a uniformly random axis by an angle
    uniform in [0, max_deg] (seeded). A robot in block b is in frame Q_r J_b. Training only: training remaps an example of
    robot r to r + b * n_robots and its start / goal wrist rotations R -> R Q_r J_b; evaluation and selection are unjittered."""
    from scipy.spatial.transform import Rotation
    from .robots import RobotBank, relabel_base
    rng = np.random.default_rng(seed)
    Js = [np.eye(3)]
    for _ in range(k - 1):
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        Js.append(Rotation.from_rotvec(ax * np.radians(rng.uniform(0.0, max_deg))).as_matrix())
    descs = [relabel_base(d, J) if b else d for b, J in enumerate(Js) for d in bank_c.descs]
    big = RobotBank(descs, device=dev, surface_sampling=bank_c.surface_sampling)
    assert torch.equal(big.surf_idx[: len(bank_c.descs)], bank_c.surf_idx)
    return big, torch.as_tensor(np.stack(Js), dtype=torch.float32, device=dev)


def world_labels(rb):
    B = len(rb.r)
    return contact_set_label(rb.c_pos, rb.c_normal, rb.c_valid, torch.eye(3, device=rb.c_pos.device).expand(B, 3, 3),
                             torch.zeros(B, 3, device=rb.c_pos.device))


@torch.no_grad()
def contact_eval(model, psi, rec, bs=1024):
    """Internal contact stage on a pool (world frame): matched position/normal error over true contacts, count acc."""
    model.eval()
    pe, ne, ca, cnt = [], [], [], []
    for s in range(0, len(rec), bs):
        rb = rec.index(torch.arange(s, min(s + bs, len(rec)), device=rec.r.device))
        pos, nrm, lg = model.predict_contacts(psi(rb.c_pos, rb.c_normal, rb.c_valid))
        gp, gn, gv = world_labels(rb)
        _, a = model.contacts.set_loss(pos, nrm, lg, gp, gn, gv)
        S = model.contacts.c.slots
        K = gp.shape[1]
        if K < S:
            gp = torch.nn.functional.pad(gp, (0, 0, 0, S - K)); gn = torch.nn.functional.pad(gn, (0, 0, 0, S - K))
            gv = torch.nn.functional.pad(gv, (0, S - K), value=False)
        tp, tn, tv = (x.gather(1, a[..., None].expand_as(x)) if x.dim() == 3 else x.gather(1, a) for x in (gp, gn, gv))
        d = (pos - tp).norm(dim=-1) * 1000
        ang = torch.rad2deg(torch.acos((nrm * tn).sum(-1).clamp(-1, 1)))
        m = tv.float()
        pe.append((d * m).sum(1) / m.sum(1)); ne.append((ang * m).sum(1) / m.sum(1))
        _, v, _ = pack_contacts(pos, nrm, lg)
        cnt.append(v.sum(1).float()); ca.append((v.sum(1) == gv.sum(1)).float())
    model.train()
    c = lambda x: float(torch.cat(x).mean())  # noqa: E731
    return {"contact_pos_mm": c(pe), "contact_normal_deg": c(ne), "count_acc": c(ca), "pred_count_mean": c(cnt),
            "true_count_mean": float(rec.c_valid.sum(1).float().mean())}


def grad_norm(params):
    g = [p.grad.detach().flatten() for p in params if p.grad is not None]
    return float(torch.cat(g).norm()) if g else 0.0


def run_checks(model, psi, bank, train, cfg, mc, noise, dev):
    """Gradient path / packing / frozen-psi checks on one real batch. Returns dict with 'pass'.
    The decoder's root/joint output heads are zero-initialised (as in the reference decoder), so at step 0 the motion
    loss is input-independent and its gradient into the contact predictor is exactly zero by construction. The
    path checks therefore run on a deep COPY whose two final head layers get small random weights; the model that
    is trained is untouched (its motion->contact gradient is logged from the first steps instead)."""
    import copy
    with torch.no_grad():
        zero_heads = all(float(m[-1].weight.abs().max()) == 0.0 for m in (model.decoder.root_head, model.decoder.joint_head))
    model = copy.deepcopy(model)
    g0 = torch.Generator(device="cpu").manual_seed(7)
    with torch.no_grad():
        for m in (model.decoder.root_head, model.decoder.joint_head):
            m[-1].weight.copy_(torch.randn(m[-1].weight.shape, generator=g0) * 1e-2)
    amp0 = getattr(model.decoder, "amp", True)
    model.decoder.amp = False  # fp32 for the finite-difference comparison
    gen = torch.Generator().manual_seed(123)
    sampler = BalancedSampler(train.to("cpu"), bank.family, seed=123)
    rb = train.index(sampler.sample(64).to(dev))
    sg = draw_start(bank, rb, gen, **noise)
    z = psi(rb.c_pos, jitter_normals(rb.c_normal, cfg["normal_noise_rad"], gen), rb.c_valid)
    C = {}
    C["psi_frozen"] = (not any(p.requires_grad for p in psi.parameters())) and not z.requires_grad
    # packing == the two-stage evaluation's packing (bridge_contacts + RawContacts) on the same predictions
    pos, nrm, lg = model.predict_contacts(z)
    zc, v, _ = pack_contacts(pos, nrm, lg)
    o = lg.argsort(1, descending=True)
    p2 = pos.gather(1, o[..., None].expand_as(pos)); n2 = nrm.gather(1, o[..., None].expand_as(nrm))
    v2 = lg.gather(1, o).sigmoid() > 0.5; v2[:, 0] = True
    C["packing_matches_two_stage_max_abs"] = float((zc - RawContacts()(p2, n2, v2)).detach().abs().max())
    # motion-loss gradient reaches the contact predictor through positions/normals; not through existence
    model.zero_grad(set_to_none=True)
    pos.retain_grad(); nrm.retain_grad(); lg.retain_grad()
    zc, v, _ = pack_contacts(pos, nrm, lg)
    out = model.decoder(bank, rb.r, sg.qc1, sg.R1, sg.t1, zc)
    tr_root, tr_j = target_residuals(bank, rb.r, sg.qc1, sg.R1, sg.t1, sg.qcg, sg.Rg, sg.tg, mc)
    fam = sorted(set(bank.family)); fi = torch.tensor([fam.index(f) for f in bank.family], device=dev)
    lm, _, _ = residual_loss(out, tr_root, tr_j, bank.coord_valid[rb.r], fi[rb.r], len(fam))
    lm.backward()
    C["motion_grad_pos_norm"] = float(pos.grad.norm()); C["motion_grad_normal_norm"] = float(nrm.grad.norm())
    C["motion_grad_logit_norm"] = float(lg.grad.norm()) if lg.grad is not None else 0.0
    C["motion_grad_contact_params_norm"] = grad_norm(model.contacts.parameters())
    C["motion_grad_decoder_params_norm"] = grad_norm(model.decoder.parameters())
    # gradient only on valid slots (invalid slots are zeroed in packing)
    vs = v.gather(1, torch.argsort(o, 1))  # validity back in slot order
    C["motion_grad_on_invalid_slots"] = float(pos.grad[~vs].abs().max()) if (~vs).any() else 0.0
    # central directional derivative of the motion loss along the autograd gradient of ALL predicted positions
    # (through transform + packing); a single-coordinate fp32 difference is below the loss's rounding resolution.
    with torch.no_grad():
        gpos = pos.grad.detach().clone()
        d = gpos / gpos.norm()
        eps = 2e-3  # metres along the unit direction
        def L(sgn):
            zz, _, _ = pack_contacts(pos.detach() + sgn * eps * d, nrm.detach(), lg.detach())
            oo = model.decoder(bank, rb.r, sg.qc1, sg.R1, sg.t1, zz)
            return float(residual_loss(oo, tr_root, tr_j, bank.coord_valid[rb.r], fi[rb.r], len(fam))[0].double())
        fd = (L(1) - L(-1)) / (2 * eps)
    C["fd_grad_pos"] = fd; C["autograd_grad_pos"] = float(gpos.norm())  # directional derivative along g = |g|
    # contact loss: gradient to the contact predictor only
    model.zero_grad(set_to_none=True)
    pos, nrm, lg = model.predict_contacts(z)
    L_, _ = model.contacts.set_loss(pos, nrm, lg, *world_labels(rb))
    L_["total"].backward()
    C["contact_grad_decoder_params_norm"] = grad_norm(model.decoder.parameters())
    C["contact_grad_contact_params_norm"] = grad_norm(model.contacts.parameters())
    C["init_losses"] = {"motion": float(lm), **{k: float(v_) for k, v_ in L_.items()}}
    model.zero_grad(set_to_none=True)
    model.decoder.amp = amp0
    rel = abs(C["fd_grad_pos"] - C["autograd_grad_pos"]) / max(1e-8, abs(C["fd_grad_pos"]) + abs(C["autograd_grad_pos"]))
    C["fd_rel_err"] = rel
    C["trained_model_heads_zero_init"] = zero_heads
    C["note"] = "path checks on a copy with small random output heads; trained model unchanged (zero-init heads)"
    C["pass"] = bool(C["psi_frozen"] and C["packing_matches_two_stage_max_abs"] < 1e-6 and C["motion_grad_pos_norm"] > 0
                     and C["motion_grad_contact_params_norm"] > 0 and C["motion_grad_logit_norm"] == 0.0
                     and C["motion_grad_on_invalid_slots"] == 0.0 and C["contact_grad_decoder_params_norm"] == 0.0
                     and rel < 0.1)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--checks_only", action="store_true")
    a = ap.parse_args()
    cfg = J1_DEFAULTS | load_config(a.config, a.set)
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    bank = build_bank(cfg, dev)
    assert bank.surface_sampling == "hand_frame", "J1 uses the corrected surface sampling"
    families = sorted(set(bank.family))
    fam_index = torch.tensor([families.index(f) for f in bank.family], device=dev)
    train = load_pool(cfg["train"], bank).to(dev)
    val = load_pool(cfg["val"], bank).to(dev)
    extra = {k: load_pool(v, bank).to(dev) for k, v in cfg.get("extra_eval", {}).items()}
    mc = ScratchConfig.from_dict(cfg["model"])
    ref = torch.load(cfg["set_config_from"], map_location="cpu", weights_only=False)  # config only; weights NOT loaded
    scfg = SetBridgeConfig(**ref["config"])
    model = JointContactGET(mc, scfg).to(dev)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev)
    noise = start_noise(cfg)
    # contact-predictor z standardisation from the training pool (clean normals, as the reference translator)
    with torch.no_grad():
        zs = torch.cat([psi(train.c_pos[s:s + 4096], train.c_normal[s:s + 4096], train.c_valid[s:s + 4096]) for s in range(0, len(train), 4096)])
        model.contacts.set_z_stats(zs)
    n_params = {"contacts": sum(p.numel() for p in model.contacts.parameters()), "decoder": sum(p.numel() for p in model.decoder.parameters())}
    checks = run_checks(model, psi, bank, train, cfg, mc, noise, dev)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print("checks", json.dumps(checks), flush=True)
    assert checks["pass"], "J1 gradient/packing checks failed"
    if a.checks_only:
        return

    val_sg = fixed_start(bank, val, cfg["val_start_seed"], **noise)
    val_sg = type(val_sg)(**{k: getattr(val_sg, k).to(dev) for k in val_sg.__dataclass_fields__})
    extra_sg = {}
    for k, v in extra.items():
        g = fixed_start(bank, v, cfg["val_start_seed"], **noise)
        extra_sg[k] = type(g)(**{f: getattr(g, f).to(dev) for f in g.__dataclass_fields__})
    # BW-1 monitoring (docs/bw1_proposal.md; default off): the same fixed evaluation records with the start noise x
    # start_wide_scale (x3 if unset), own seeded generator as fixed_start, so no training RNG is touched.
    mon = bool(cfg.get("monitor_wide"))
    if mon:
        wscale = float(cfg["start_wide_scale"]) if float(cfg["start_wide_scale"]) > 1 else 3.0
        wnoise = {k_: v_ * wscale for k_, v_ in noise.items()}
        mon_sg = {}
        for k, v in [("val", val)] + list(extra.items()):
            g = fixed_start(bank, v, cfg["val_start_seed"], **wnoise)
            mon_sg[k] = type(g)(**{f: getattr(g, f).to(dev) for f in g.__dataclass_fields__})
        print(f"monitor_wide: x{wscale} start-noise evaluation of val + {len(extra)} extra pools at every eval", flush=True)
    snaps = sorted(int(x) for x in (cfg.get("snapshot_steps") or []))
    opt = torch.optim.AdamW([{"params": model.decoder.parameters(), "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]},
                             {"params": model.contacts.parameters(), "lr": cfg["contacts_lr"], "weight_decay": cfg["contacts_weight_decay"]}])
    W, Tt = cfg["warmup_steps"], cfg["total_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / W) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / Tt))))
    step, best, rng_ck = 0, None, None
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        rng_ck = ck.get("rng")  # BW-1 auto-resume: RNG streams, present only in checkpoints written by this code
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck.get("best")
        print(f"resumed from step {step}")
    elif cfg.get("init_ckpt"):  # CL-FT: start from the base weights (raw or EMA snapshot / best.pt); optimiser and EMA fresh
        from . import paths as _p
        ip = _p.expand(cfg["init_ckpt"])
        model.load_state_dict(torch.load(ip, map_location=dev, weights_only=False)["model"])
        print(f"init from {ip} (sha16 {sha16(ip)})", flush=True)
    # EMA tracking (docs/bigdata_proposal.md 0c): an exponential moving average of the weights, kept alongside training only.
    # It never enters the forward pass, loss, optimiser or any RNG, so the raw trajectory is unchanged; gates / selection stay on
    # the raw checkpoints, the EMA is evaluated and checkpointed separately (ema_best.pt, same selection rule).
    ema, ema_best = None, None
    if cfg["ema_decay"] is not None:
        import copy
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        if (out / "last.pt").exists():
            assert "ema" in ck, "resuming an EMA run from a checkpoint without EMA state"
            ema.load_state_dict(ck["ema"]); ema_best = ck.get("ema_best")
        print(f"ema tracking: decay {cfg['ema_decay']}", flush=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    data_files = sorted({s["npz"] for s in cfg["train"] + cfg.get("val", []) + sum(cfg.get("extra_eval", {}).values(), [])})
    prov = {"kind": "J1 joint contact->GET", "surface_sampling": bank.surface_sampling,
            "surf_idx_sha16": hashlib.sha256(bank.surf_idx.cpu().numpy().tobytes()).hexdigest()[:16],
            "n_params": n_params, "psi_ckpt_sha16": psi.ckpt_sha, "set_config_from": cfg["set_config_from"],
            "contact_weight": cfg["contact_weight"], "model_repo": git_state(Path(__file__).parents[3]),
            "data_sha16": {f: sha16(f) for f in data_files}, "n_train": len(train), "n_val": len(val),
            "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else None}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"params {n_params} on {dev}; train {len(train)} / val {len(val)}", flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    sampler = BalancedSampler(train.to("cpu"), bank.family, seed=cfg["seed"])
    aug = cfg.get("base_frame_aug")
    if aug:  # training batches use the augmented bank; checks, evaluation and selection use the original (identity) bank
        bank_tr, Qaug = frame_aug_bank(bank, int(aug["k"]), int(aug["seed"]), dev)
        fam_tr = fam_index.repeat(int(aug["k"]))
        n_rob = len(bank.descs)
        print(f"base_frame_aug: {int(aug['k'])} base frames x {n_rob} robots", flush=True)
    else:
        bank_tr, fam_tr = bank, fam_index
    canon = bool(cfg.get("canonical_frame"))
    evm = model  # the model as evaluated / selected
    evm_ema = ema
    if canon:  # CF: every robot in its canonical palm frame for training, evaluation and selection
        assert not aug, "canonical_frame and base_frame_aug are separate arms"
        from .canonical import CanonicalFrame
        from .robots import canonical_bank
        corig = bool(cfg.get("canonical_origin"))  # CF-O (docs/canonical_origin_proposal.md)
        bank_tr, Qc, cinfo = canonical_bank(bank, origin=corig)
        Oc = torch.as_tensor([i["o"] for i in cinfo], dtype=Qc.dtype, device=Qc.device) if corig else None
        evm = CanonicalFrame(model, origin=corig)
        evm._cache[(id(bank), tuple(bank.names), str(bank.lower.device))] = (bank_tr, Qc, Oc)
        if ema is not None:
            evm_ema = CanonicalFrame(ema, origin=corig)
            evm_ema._cache[(id(bank), tuple(bank.names), str(bank.lower.device))] = (bank_tr, Qc, Oc)
        (out / "canonical_frames.json").write_text(json.dumps({n: {"Q": q.tolist(), **i} for n, q, i in zip(bank.names, Qc.cpu().numpy(), cinfo)}, indent=1))
        print(f"canonical_frame: {len(bank.names)} robots", flush=True)
    jit = cfg.get("canonical_jitter")
    if jit:  # CF-J: training batches see the canonical frame tilted by a small J_b; evaluation / selection use evm (unjittered)
        assert canon and not cfg.get("canonical_origin"), "canonical_jitter needs canonical_frame (and is a separate arm from canonical_origin)"
        n_rob = len(bank.descs)
        bank_tr, Jaug = canonical_jitter_bank(bank_tr, int(jit["k"]), float(jit["max_deg"]), int(jit["seed"]), dev)
        fam_tr = fam_index.repeat(int(jit["k"]))
        ang = np.degrees(np.arccos(np.clip((np.einsum("bii->b", Jaug.cpu().numpy()) - 1) / 2, -1, 1)))
        (out / "canonical_jitter.json").write_text(json.dumps({"J": Jaug.cpu().numpy().tolist(), "angle_deg": ang.tolist(), **jit}, indent=1))
        print(f"canonical_jitter: {int(jit['k'])} frames (angles {ang.min():.1f}-{ang.max():.1f} deg) x {n_rob} robots", flush=True)
    teachers, tmatch, tassign, trec = None, None, None, None
    if cfg.get("distill_teachers"):  # CF-3d: ensemble distillation (docs/cf3_distillation_proposal.md)
        assert not aug and not jit and not cfg.get("canonical_origin"), "distillation is a separate arm"
        from . import paths as _paths
        teachers = [load_teacher(_paths.expand(t), dev) for t in cfg["distill_teachers"]]
        alpha = float(cfg["distill_alpha"])
        (out / "distill.json").write_text(json.dumps({"teachers": cfg["distill_teachers"], "alpha": alpha}, indent=1))
        print(f"distill: {len(teachers)} teachers, alpha {alpha}", flush=True)
        if cfg.get("distill_matched"):  # CF-3f matched teachers (docs/cf3f_proposal.md)
            tmatch = teacher_match(cfg["distill_teachers"], bank, dev)
            pat = {}
            for j in range(tmatch.shape[1]):
                pat[tuple(tmatch[:, j].tolist())] = pat.get(tuple(tmatch[:, j].tolist()), 0) + 1
            (out / "distill_matched.json").write_text(json.dumps({"patterns": {"".join("1" if b else "0" for b in k): v for k, v in pat.items()}}, indent=1))
            print("distill_matched: teacher patterns over robots", {"".join("1" if b else "0" for b in k): v for k, v in pat.items()}, flush=True)
        if cfg.get("distill_groups") or cfg.get("distill_record_groups"):  # CF-3g split-trained teachers (docs/cf3g_split_teachers.md)
            assert not cfg.get("distill_matched"), "distill_groups and distill_matched are separate arms"
            tassign = teacher_groups(cfg, bank, dev)
            trec = record_teacher_mask(cfg, train, tassign)
            pat, rpat = {}, {}
            for j in range(tassign.shape[1]):
                k = "".join("1" if b else "0" for b in tassign[:, j].tolist())
                pat[k] = pat.get(k, 0) + 1
            for row, cnt in zip(*torch.unique(trec.cpu(), dim=0, return_counts=True)):
                rpat["".join("1" if b else "0" for b in row.tolist())] = int(cnt)
            (out / "distill_groups.json").write_text(json.dumps({"patterns": pat, "n_robots": int(tassign.shape[1]),
                                                                 "record_patterns": rpat, "n_records": int(trec.shape[0])}, indent=1))
            print("distill_groups: teacher patterns over robots", pat, "over training records", rpat, flush=True)
    log = open(out / "log.jsonl", "a")
    sgen = torch.Generator().manual_seed(cfg["seed"] + 1000 + step)
    if rng_ck is not None:  # resume the exact RNG streams (sampler, start draws, torch / numpy global) where they stopped
        # last.pt is loaded with map_location=dev: RNG states must go back to CPU ByteTensors
        sampler.gen.set_state(rng_ck["sampler"].cpu()); sgen.set_state(rng_ck["sgen"].cpu()); torch.set_rng_state(rng_ck["torch"].cpu())
        np.random.set_state(rng_ck["numpy"])
        if dev.type == "cuda" and rng_ck.get("cuda") is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in rng_ck["cuda"]])
        print(f"resumed RNG state at step {step}", flush=True)

    K_cl = int(cfg["cl_unroll_k"])
    cgen = None
    if K_cl > 1:  # CL-FT generator: unroll subset, controller fractions, phases, goal motion, z normal jitter of calls 2..K
        from . import closed_loop_ft as clft
        assert not aug and not jit and not cfg.get("canonical_origin") and teachers is None, "CL-FT: canonical frame, no teachers"
        cgen = torch.Generator().manual_seed(cfg["seed"] + 2000 + step)
        if rng_ck is not None and rng_ck.get("cgen") is not None:
            cgen.set_state(rng_ck["cgen"].cpu())
        print(f"CL-FT: unroll K={K_cl} on {cfg['cl_unroll_frac']} of each batch", flush=True)

    def rng_state():
        return {"cgen": cgen.get_state() if cgen is not None else None,
                "sampler": sampler.gen.get_state(), "sgen": sgen.get_state(), "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(), "cuda": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None}

    def save(path, extra_=None):
        tmp = Path(str(path) + ".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best,
                    "config": cfg, "model_config": mc.to_dict(), "set_config": scfg.to_dict(), "kind": "joint_contact_get"}
                   | ({"ema": ema.state_dict(), "ema_best": ema_best} if ema is not None else {}) | {"rng": rng_state()} | (extra_ or {}), tmp)
        os.replace(tmp, path)

    t_last, n_last = time.time(), 0
    model.train()
    tail_frac = float(cfg.get("start_tail_frac") or 0.0)  # BW-1 part 3; 0 / None = off (draw_start as before)
    open_frac = float(cfg.get("start_open_frac") or 0.0)  # FS finger starts (4f74016 setup; her unroll_k -> our cl_unroll_k)
    sym_share = float(cfg.get("start_open_sym_share") or 0.0)
    fs2_frac = float(cfg.get("start_fs2_frac") or 0.0)  # FS v2 (KITE sample_random_q finger starts, full weight)
    if fs2_frac:
        assert 0 < fs2_frac < 1 and not open_frac and int(cfg.get("cl_unroll_k") or 1) == 1, "FS v2: alone (no v1 keys, no unroll)"
        print(f"FS v2 finger starts: {fs2_frac} of examples, KITE sample_random_q on the active finger joints, full weight", flush=True)
    if open_frac:
        assert 0 < open_frac < 1 and 0 < float(cfg["start_open_max"]) <= 1 and cfg["start_open_weight"] in ("inv_mult", "inv_mult2", "none")
        assert int(cfg.get("cl_unroll_k") or 1) == 1
        assert 0 <= sym_share <= 1 and float(cfg["start_open_sym_lo"]) < 0 < float(cfg["start_open_sym_hi"])
        print(f"FS finger starts: {open_frac} of examples (her open_fingers), {sym_share} of those symmetric "
              f"(d ~ U[{cfg['start_open_sym_lo']}, {cfg['start_open_sym_hi']}] x range); joint weight {cfg['start_open_weight']}", flush=True)
    if tail_frac:
        assert cfg["start_wide_frac"] == 0 and K_cl == 1 and teachers is None, "PF: tail starts only (no wide mix, unroll or teachers)"
        assert 0 < tail_frac < 1 and float(cfg["start_tail_max_mult"]) > 1 and cfg["start_tail_weight"] in ("inv_mult2", "inv_mult", "none")
        print(f"tail starts: frac {tail_frac} at log-uniform [1, {cfg['start_tail_max_mult']}]x KITE noise {noise}; loss weight "
              f"{cfg['start_tail_weight']}", flush=True)
    while step < Tt and not stop["flag"]:
        idx = sampler.sample(cfg["batch_size"]).to(dev)
        rb = train.index(idx)
        mult = None
        if tail_frac:  # BW-1 part 3 (ported CF-3h tail): KITE-noise starts, a fraction at log-uniform [1, max]x (one m per example)
            sg, mult = draw_start_tail(bank, rb, sgen, noise, tail_frac, float(cfg["start_tail_max_mult"]))
        else:
            sg = draw_start(bank, rb, sgen, **noise)
        wide = None
        if cfg["start_wide_frac"] > 0:  # lag robustness (docs/lag_robustness_proposal.md): a fraction of starts drawn wider
            sgw = draw_start(bank, rb, sgen, **{k_: v_ * cfg["start_wide_scale"] for k_, v_ in noise.items()})
            wide = (torch.rand(len(rb.r), generator=sgen) < cfg["start_wide_frac"]).to(dev)
            sg = type(sg)(**{f_: torch.where(wide.view(-1, *([1] * (getattr(sg, f_).dim() - 1))), getattr(sgw, f_), getattr(sg, f_))
                             for f_ in sg.__dataclass_fields__})
        near = None
        if float(cfg["near_frac"]) > 0:  # RT-CL near-grasp starts, after the tail / wide blocks; per-step generator (resume-safe)
            ngen = torch.Generator().manual_seed(int(cfg["seed"]) * 1_000_003 + 3000 + step)
            sg, near = draw_near(bank, rb, sg, ngen, cfg, dev)
        w_j, fs_mask, fs_sym_mask = None, None, None
        if open_frac:  # FS finger starts (4f74016 + our symmetric half), after the tail / wide blocks; own generator
            sg, fs_mask, fs_sym_mask, w_j = fs_finger_starts(bank, rb, sg, cfg, noise, step, dev)
            wide = fs_mask if wide is None else (wide | fs_mask)  # as 4f74016: GT in the teacher term (no effect without teachers)
        elif fs2_frac:  # FS v2, after the tail / wide blocks; own generator; no loss weight
            sg, fs_mask = fs2_finger_starts(bank, rb, sg, cfg, step, dev)
            wide = fs_mask if wide is None else (wide | fs_mask)  # as v1: GT in a teacher term (BW-1 has no teachers)
        z = psi(rb.c_pos, jitter_normals(rb.c_normal, cfg["normal_noise_rad"], sgen), rb.c_valid)
        r_tr = rb.r
        sg_nat, Qb = sg, None
        if aug:  # same physical example, base frame re-expressed by Q_b (world poses unchanged; contacts and z unchanged)
            b = torch.randint(0, len(Qaug), (len(rb.r),), generator=sgen).to(dev)
            Qb = Qaug[b]
            r_tr = rb.r + b * n_rob
            sg = type(sg)(**{**{k: getattr(sg, k) for k in sg.__dataclass_fields__}, "R1": sg.R1 @ Qb, "Rg": sg.Rg @ Qb})
        elif canon and jit:  # same physical example in its robot's canonical frame tilted by J_b (training only)
            b = torch.randint(0, len(Jaug), (len(rb.r),), generator=sgen).to(dev)
            Qb = Qc[rb.r] @ Jaug[b]
            r_tr = rb.r + b * n_rob
            sg = type(sg)(**{**{k: getattr(sg, k) for k in sg.__dataclass_fields__}, "R1": sg.R1 @ Qb, "Rg": sg.Rg @ Qb})
        elif canon:  # same physical example in the canonical palm frame of its robot (CF-O: and its canonical origin)
            Qb = Qc[rb.r]
            upd = {"R1": sg.R1 @ Qb, "Rg": sg.Rg @ Qb}
            if Oc is not None:
                Ob = Oc[rb.r][..., None]
                upd |= {"t1": sg.t1 + (sg.R1 @ Ob).squeeze(-1), "tg": sg.tg + (sg.Rg @ Ob).squeeze(-1)}
            sg = type(sg)(**{**{k: getattr(sg, k) for k in sg.__dataclass_fields__}, **upd})
        out_m = model(bank_tr, r_tr, sg.qc1, sg.R1, sg.t1, z)
        tr_root, tr_j = target_residuals(bank_tr, r_tr, sg.qc1, sg.R1, sg.t1, sg.qcg, sg.Rg, sg.tg, mc)
        w_ex = None
        if tail_frac and cfg["start_tail_weight"] == "inv_mult2":  # as extender: 1/m^2 (squared residuals in KITE units)
            w_ex = 1.0 / mult ** 2
        elif tail_frac and cfg["start_tail_weight"] == "inv_mult":
            w_ex = 1.0 / mult
        lm, lr_, lj_ = residual_loss(out_m, tr_root, tr_j, bank_tr.coord_valid[r_tr], fam_tr[r_tr], len(families), w_ex, w_j)
        fs_log = {}
        if fs_mask is not None and fs2_frac:  # FS v2: the finger-start examples' loss (full weight), logged separately
            fs_log = {"train/fs_n": float(fs_mask.sum()), "train/fs": float((lr_ + lj_)[fs_mask].mean()) if fs_mask.any() else float("nan")}
        elif fs_mask is not None:  # FS: the finger-start examples' (weighted) loss, logged separately
            wj_ = w_j if w_j is not None else torch.ones_like(lj_)
            n_sym = float(fs_sym_mask.sum()) if fs_sym_mask is not None else 0.0
            fs_log = {"train/fs_n": float(fs_mask.sum()), "train/fs_open_n": float(fs_mask.sum()) - n_sym, "train/fs_sym_n": n_sym,
                      "train/fs": float((lr_ + lj_ * wj_)[fs_mask].mean()) if fs_mask.any() else float("nan")}
        lm_gt = lm_t = None
        if teachers is not None:
            td_root, td_j = distill_targets(teachers, bank, bank_tr, rb.r, r_tr, sg_nat, sg, Qb if canon else None, z, mc, tmatch, tassign,
                                            trec[idx] if trec is not None else None)
            if wide is not None:  # wide starts: teachers were trained near the goal only -> ground-truth targets there
                td_root = torch.where(wide[:, None], tr_root, td_root); td_j = torch.where(wide[:, None], tr_j, td_j)
            lm_t, _, _ = residual_loss(out_m, td_root, td_j, bank_tr.coord_valid[r_tr], fam_tr[r_tr], len(families), w_ex, w_j)  # as 4f74016
            lm_gt = lm
            lm = (1 - alpha) * lm_gt + alpha * lm_t
        cl_log = {}
        if K_cl > 1:  # CL-FT calls 2..K on a random subset; no gradient between calls (detached starts, frozen psi)
            u = (torch.rand(len(rb.r), generator=cgen) < float(cfg["cl_unroll_frac"])).to(dev)
            if cfg["cl_on_near"]:  # RT-CL: unroll exactly the near-grasp starts (the draw above keeps cgen's stream unchanged)
                u = near
            iu = u.nonzero().squeeze(1)
            cl_log["train/cl_n"] = float(len(iu))
            if len(iu):
                ru = r_tr[iu]
                a_p, a_r, a_f, ph = clft.draw_episode(len(iu), cgen, cfg, dev)
                qc, R_, t_ = sg.qc1[iu], sg.R1[iu], sg.t1[iu]
                qg, Rg_, tg_ = sg.qcg[iu], sg.Rg[iu], sg.tg[iu]
                cp, cn, cvld = rb.c_pos[iu], rb.c_normal[iu], rb.c_valid[iu]
                pred = {k_: out_m[k_][iu] for k_ in ("qc", "R", "t")}
                for kk in range(2, K_cl + 1):
                    qc, R_, t_ = clft.controller(bank_tr, ru, qc, R_, t_, pred, a_p, a_r, a_f, cfg["cl_rot_cap_deg"])
                    dt, dR = clft.draw_goal_motion(len(iu), cgen, cfg, clft.phase_scale(ph, kk), dev, t_.dtype)
                    tg_, Rg_, cp, cn = clft.move_goal(tg_, Rg_, cp, cn, cvld, dt, dR)
                    with torch.no_grad():
                        zk = psi(cp, jitter_normals(cn, cfg["normal_noise_rad"], cgen), cvld)
                    ok = model(bank_tr, ru, qc, R_, t_, zk)
                    trk_root, trk_j = target_residuals(bank_tr, ru, qc, R_, t_, qg, Rg_, tg_, mc)
                    lk, _, _ = residual_loss(ok, trk_root, trk_j, bank_tr.coord_valid[ru], fam_tr[ru], len(families))
                    wk = float(cfg["cl_weights"][kk - 2]) if cfg["cl_weights"] else float(cfg["cl_weight"])
                    lm = lm + wk * lk
                    cl_log[f"train/cl_motion_{kk}"] = lk.item()
                    pred = {k_: ok[k_] for k_ in ("qc", "R", "t")}
        if float(cfg["fp_frac"]) > 0:  # RT-CL fixed-point term: started exactly at the goal, the decoder must stay there
            fgen = torch.Generator().manual_seed(int(cfg["seed"]) * 1_000_003 + 4000 + step)
            ifp = (torch.rand(len(rb.r), generator=fgen) < float(cfg["fp_frac"])).nonzero().squeeze(1).to(dev)
            if len(ifp):
                rf = r_tr[ifp]
                of = model(bank_tr, rf, sg.qcg[ifp], sg.Rg[ifp], sg.tg[ifp], z[ifp])
                fr_root, fr_j = target_residuals(bank_tr, rf, sg.qcg[ifp], sg.Rg[ifp], sg.tg[ifp], sg.qcg[ifp], sg.Rg[ifp], sg.tg[ifp], mc)
                lfp, _, _ = residual_loss(of, fr_root, fr_j, bank_tr.coord_valid[rf], fam_tr[rf], len(families))
                lm = lm + float(cfg["fp_weight"]) * lfp
                cl_log["train/fp"] = lfp.item()
        if near is not None:
            cl_log["train/near_n"] = float(near.sum())
        CL, _ = model.contacts.set_loss(*out_m["contact_set"], *world_labels(rb))
        loss = lm + cfg["contact_weight"] * CL["total"]
        log_now = (step + 1) % cfg["log_every"] == 0
        if log_now:  # motion-only gradient reaching the contact predictor (diagnostic, every log step)
            gm = torch.autograd.grad(lm, list(model.contacts.parameters()), retain_graph=True, allow_unused=True)
            g_motion_contacts = float(torch.cat([g.flatten() for g in gm if g is not None]).norm()) if any(g is not None for g in gm) else 0.0
            gc = torch.autograd.grad(CL["total"], list(model.contacts.parameters()), retain_graph=True, allow_unused=True)
            g_contact_contacts = float(torch.cat([g.flatten() for g in gc if g is not None]).norm())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn_d = torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), cfg["grad_clip"])
        gn_c = torch.nn.utils.clip_grad_norm_(model.contacts.parameters(), cfg["contacts_grad_clip"])
        opt.step(); sched.step()
        if ema is not None:  # tracking only: reads the raw weights after the step, writes only the EMA copy
            with torch.no_grad():
                d = float(cfg["ema_decay"])
                for pe, p_ in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(p_.detach(), alpha=1.0 - d)
                for be, b_ in zip(ema.buffers(), model.buffers()):
                    be.copy_(b_)
        step += 1
        n_last += len(idx)
        if log_now:
            v = out_m["contact_valid"]
            row = {"step": step, "lr": sched.get_last_lr()[0], "lr_contacts": sched.get_last_lr()[1], "train/loss": loss.item(),
                   "train/motion": lm.item(), **cl_log, **fs_log, **({"train/tail_frac": float((mult > 1).float().mean()), "train/tail_mult_mean": float(mult.mean()),
                                                            "train/tail_weight_mean": float(w_ex.mean()) if w_ex is not None else 1.0} if mult is not None else {}), **({"train/motion_near_ex": float((lr_ + lj_)[~wide].mean()) if (~wide).any() else float("nan"),
                                                  "train/motion_wide_ex": float((lr_ + lj_)[wide].mean()) if wide.any() else float("nan"),
                                                  "train/wide_frac": float(wide.float().mean())} if mon and wide is not None else {}), **({"train/motion_gt": lm_gt.item(), "train/motion_teacher": lm_t.item()} if lm_t is not None else {}), "train/root": lr_.mean().item(), "train/joint": lj_.mean().item(),
                   "train/contact": CL["total"].item(), "train/contact_pos": CL["pos"].item(), "train/contact_normal": CL["normal"].item(),
                   "train/contact_exist": CL["exist"].item(), "train/contact_weighted": cfg["contact_weight"] * CL["total"].item(),
                   "grad/decoder": float(gn_d), "grad/contacts": float(gn_c), "grad/contacts_from_motion": g_motion_contacts,
                   "grad/contacts_from_contact": g_contact_contacts,
                   "count/pred_mean": float(v.sum(1).float().mean()), "count/true_mean": float(rb.c_valid.sum(1).float().mean()),
                   "count/acc": float((v.sum(1) == rb.c_valid.sum(1)).float().mean()),
                   "examples_per_s": n_last / (time.time() - t_last),
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0}
            log.write(json.dumps(row) + "\n"); log.flush()
            print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
            t_last, n_last = time.time(), 0
        if step % cfg["eval_every"] == 0 or step == Tt:
            res = evaluate(evm, psi, bank, val, val_sg, cfg, families)
            key = (res["all/model/success"], -res["all/model/contact_mm"])
            for k, v_ in extra.items():
                res |= {f"{k}:{m}": x for m, x in evaluate(evm, psi, bank, v_, extra_sg[k], cfg, families).items()}
            res["contacts/val"] = contact_eval(model, psi, val)
            res |= {f"contacts/{k}": contact_eval(model, psi, v_) for k, v_ in extra.items()}
            log.write(json.dumps({"step": step, "eval": res}) + "\n"); log.flush()
            brief = {k: round(x, 3) for k, x in res.items() if isinstance(x, float) and k.split("/")[-1] in ("contact_mm", "success")
                     and "robot_macro" not in k and "/wrist_only/" not in k and "/noop/" not in k}
            print(json.dumps({"step": step, **brief, "contacts/val": res["contacts/val"]}), flush=True)
            if best is None or key > tuple(best["key"]):
                best = {"key": list(key), "step": step}
                save(out / "best.pt", {"selected_on": "val macro success, then macro contact_mm"})
            if ema is not None:  # EMA weights: same evaluation and selection rule, reported alongside (never gates)
                res_e = evaluate(evm_ema, psi, bank, val, val_sg, cfg, families)
                for k, v_ in extra.items():
                    res_e |= {f"{k}:{m}": x for m, x in evaluate(evm_ema, psi, bank, v_, extra_sg[k], cfg, families).items()}
                log.write(json.dumps({"step": step, "eval_ema": res_e}) + "\n"); log.flush()
                key_e = (res_e["all/model/success"], -res_e["all/model/contact_mm"])
                if ema_best is None or key_e > tuple(ema_best["key"]):
                    ema_best = {"key": list(key_e), "step": step}
                    tmp = out / "ema_best.pt.tmp"
                    torch.save({"model": ema.state_dict(), "step": step, "best": ema_best, "config": cfg, "model_config": mc.to_dict(),
                                "set_config": scfg.to_dict(), "kind": "joint_contact_get", "weights": "ema",
                                "selected_on": "val macro success, then macro contact_mm (EMA weights)"}, tmp)
                    os.replace(tmp, out / "ema_best.pt")
            if mon:  # evaluation only: x3 start noise on the same records (raw, and EMA if tracked)
                for who, m_ in [("eval_wide", evm)] + ([("eval_ema_wide", evm_ema)] if ema is not None else []):
                    res_w = {}
                    for k, v_ in [("val", val)] + list(extra.items()):
                        r_ = evaluate(m_, psi, bank, v_, mon_sg[k], cfg, families)
                        res_w |= r_ if k == "val" else {f"{k}:{m}": x for m, x in r_.items()}
                    log.write(json.dumps({"step": step, who: res_w}) + "\n"); log.flush()
                    print(json.dumps({"step": step, f"{who}/all/model/contact_mm": round(res_w["all/model/contact_mm"], 3)}), flush=True)
        if step in snaps:  # BW-1 snapshots (default off): raw and EMA weights at the listed steps, kept
            save(out / f"snap_{step}_raw.pt", {"weights": "raw"})
            if ema is not None:
                tmp = out / f"snap_{step}_ema.pt.tmp"
                torch.save({"model": ema.state_dict(), "step": step, "config": cfg, "model_config": mc.to_dict(),
                            "set_config": scfg.to_dict(), "kind": "joint_contact_get", "weights": "ema"}, tmp)
                os.replace(tmp, out / f"snap_{step}_ema.pt")
        if step % cfg["ckpt_every"] == 0:
            save(out / "last.pt")
    save(out / "last.pt")
    if step >= Tt:
        (out / "DONE").write_text(json.dumps({"best": best, "wall_end": time.time()}))


if __name__ == "__main__":
    main()
