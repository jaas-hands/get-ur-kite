"""BW-1 part 2 (docs/bw1_part2_proposal.md): closed-loop, wrist-focused fine-tune (CL-FT). Pure helpers used by train_joint
when `cl_unroll_k` > 1 (default off).

- controller(): the executed partial step after a decoder call, per example: wrist position a_p of the commanded move,
  wrist rotation a_r of the commanded rotation angle capped at cap_deg per step (same axis), fingers a_f (then clamped to the
  joint limits as draw_start does). Inputs are detached: no gradient flows between calls.
- move_goal(): a rigid world motion of the goal wrist pose and its contacts together, rotation about the goal wrist
  position: x -> dR (x - tg) + tg + dt; Rg -> dR Rg (left multiplication, so it commutes with the canonical frame's right
  multiplication by Q); contact normals n -> dR n. Fingers' goal unchanged.
- draw_episode(): per unrolled example, controller fractions U[...] and the stopping phase (still / moving-then-still /
  moving), from the CL generator only (the training RNG streams are not touched).
"""
from __future__ import annotations

import math

import torch

from .rotations import axis_angle_matrix

PHASE_STILL, PHASE_MOVE_STILL, PHASE_MOVE = 0, 1, 2


def so3_log(R):
    """Rotation vector of R (B,3,3), angle in [0, pi]. angle = atan2(|w| / 2, (tr - 1) / 2): accurate at small angles in
    float32 (acos of the trace loses ~0.02 deg there)."""
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    w = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    s = w.norm(dim=-1) / 2                                   # sin(angle)
    ang = torch.atan2(s, cos)
    small = s < 1e-7
    axis = torch.where(small[:, None], torch.zeros_like(w), w / (2 * s.clamp_min(1e-12))[:, None])
    near_pi = small & (ang > 1.0)  # angle ~pi: axis from the symmetric part
    if near_pi.any():
        B = (R[near_pi] + torch.eye(3, device=R.device, dtype=R.dtype)) / 2
        i = B.diagonal(dim1=-2, dim2=-1).argmax(-1)
        col = B[torch.arange(len(i)), :, i]
        axis[near_pi] = col / col.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return axis * ang[:, None]


def so3_exp(v):
    ang = v.norm(dim=-1)
    axis = v / ang.clamp_min(1e-12)[:, None]
    return axis_angle_matrix(axis, ang)


@torch.no_grad()
def draw_episode(n, gen, cfg, device):
    u = lambda lo, hi: (lo + (hi - lo) * torch.rand(n, generator=gen)).to(device)  # noqa: E731
    a_p = u(*cfg["cl_ctrl_pos"]); a_r = u(*cfg["cl_ctrl_rot"]); a_f = u(*cfg["cl_ctrl_fingers"])
    p = torch.rand(n, generator=gen)
    still, ms = cfg["cl_phase_probs"][0], cfg["cl_phase_probs"][1]
    phase = torch.where(p < still, PHASE_STILL, torch.where(p < still + ms, PHASE_MOVE_STILL, PHASE_MOVE)).to(device)
    return a_p, a_r, a_f, phase


def phase_scale(phase, k):
    """Goal-motion speed before call k (k = 2, 3, ...): still 0; moving-then-still half speed on call 2, 0 after; moving 1."""
    ms = torch.full_like(phase, 0.5 if k == 2 else 0.0, dtype=torch.float32)
    return torch.where(phase == PHASE_MOVE, 1.0, torch.where(phase == PHASE_MOVE_STILL, ms, 0.0)).float()


@torch.no_grad()
def controller(bank, r, qc, R, t, pred, a_p, a_r, a_f, cap_deg):
    """Next start after executing a fraction of the commanded move (all detached)."""
    t_n = t + a_p[:, None] * (pred["t"].detach() - t)
    v = so3_log(R.transpose(1, 2) @ pred["R"].detach())          # commanded rotation, start wrist frame
    ang = v.norm(dim=-1)
    ex = torch.minimum(a_r * ang, torch.full_like(ang, math.radians(cap_deg)))
    R_n = R @ so3_exp(v * (ex / ang.clamp_min(1e-12))[:, None])
    q_n = qc + a_f[:, None] * (pred["qc"].detach() - qc)
    cl, cu = bank.coords_of(r, bank.lower[r]), bank.coords_of(r, bank.upper[r])
    cv = bank.coord_valid[r]
    q_n = torch.where(cv, torch.minimum(torch.maximum(q_n, cl), cu), 0.0)
    return q_n, R_n, t_n


@torch.no_grad()
def move_goal(tg, Rg, c_pos, c_normal, c_valid, dt, dR):
    """Rigid world motion about the goal wrist position, applied to the goal pose and its contacts."""
    tg_n = tg + dt
    Rg_n = dR @ Rg
    c_n = ((c_pos - tg[:, None]) @ dR.transpose(1, 2)) + tg_n[:, None]
    n_n = c_normal @ dR.transpose(1, 2)
    vm = c_valid[..., None]
    return tg_n, Rg_n, torch.where(vm, c_n, c_pos), torch.where(vm, n_n, c_normal)


@torch.no_grad()
def draw_goal_motion(n, gen, cfg, scale, device, dtype):
    dt = torch.randn(n, 3, generator=gen).to(device, dtype) * (cfg["cl_goal_xyz_mm"] / 1000.0) * scale[:, None]
    rv = torch.randn(n, 3, generator=gen).to(device, dtype) * math.radians(cfg["cl_goal_rot_deg"]) * scale[:, None]
    return dt, so3_exp(rv)
