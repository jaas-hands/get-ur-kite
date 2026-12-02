"""A J1 decoder (CF-3e, CF-3h, ...) as the action decoder of KITE's Oracle-Intent rollout, for any floating hand.

A generalised copy of Janice Shen's Barrett-only CF3eAdapter (get-ur-kite cf3e-evaluation @ 00341fe,
src/getkite/cf3e_rollout.py; credit to her for the design, the I/O conventions and the geometry guard). Her file is
not modified and nothing is imported from her branch. Like hers, it keeps KITE's episode, state feedback, controller
and success rule, and replaces only the saved-latent-to-action call; the vendored KITE checkout is never modified.

What is generalised:
  * the robot description comes from the hand KITE's runtime actually loads (runtime.robot_model.robot_path and
    .surface_artifact_path), checked against the table HANDS below (the same URDF / 4096-point template our
    benchmark uses for each hand);
  * coords = KITE's action joint order (pk_chain joint names after the six virtual joints), as for Barrett;
  * mimic joints: KITE's RobotModel never parses <mimic> (every actuated joint is an independent action
    coordinate; Barrett's URDF declares 4 mimics, Wuji's and Allegro's none), so the description is built with
    ignore_mimic=True for every hand, exactly as her adapter and our training/benchmark banks do.
Unchanged from hers: intrinsic XYZ Euler wrist, nearby_euler output unwrapping, KITE's dataset-shifted frame in and
out, no finger clamping in the adapter, and check_fk (all 4096 template points / normals vs KITE's own FK at 8 random
poses, 2e-5 tolerance) as the guard against a wrong joint order or frame.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

VIRTUAL = ["virtual_joint_" + s for s in ("x", "y", "z", "roll", "pitch", "yaw")]
# KITE manipulator name -> (URDF, 4096-point surface template), relative to KITE's root. These are the files KITE's
# runtime loads for the hand (object_suite_<hand> rollout configs) and the ones our benchmark banks use.
HANDS = {
    "barrett": ("assets/dro_urdf_robot/barrett/model_extended.urdf",
                "assets/dro_urdf_robot/barrett/surface_template_graph_n4096_3e0ba32e061c.pt"),
    "wujihand_right": ("assets/spider_robots/wujihand/right_floating.urdf",
                       "assets/spider_robots/wujihand/surface_template_graph_n4096_998694447d62.pt"),
    "allegro_right": ("assets/ohra_urdf_robot/allegro/allegro_hand_right_extended.urdf",
                      "assets/ohra_urdf_robot/allegro/surface_template_graph_n4096_ddcc74fe8fec.pt"),
}


def wrist_matrix(q):
    """Janice's: the URDF's serial virtual joints multiply Rx @ Ry @ Rz (intrinsic XYZ)."""
    return Rotation.from_euler("XYZ", np.asarray(q)[:, 3:6]).as_matrix()


def nearby_euler(matrix, previous):
    """Janice's: equivalent XYZ angles nearest the previous command, avoiding 2*pi jumps."""
    a = Rotation.from_matrix(matrix).as_euler("XYZ")
    b = np.stack((a[:, 0] + np.pi, np.pi - a[:, 1], a[:, 2] + np.pi), axis=-1)
    choices = np.stack((a, b), axis=1)
    choices += 2 * np.pi * np.round((previous[:, None] - choices) / (2 * np.pi))
    best = ((choices - previous[:, None]) ** 2).sum(-1).argmin(1)
    return choices[np.arange(len(a)), best]


def nh_entry(kite_root, manip):
    """NH (docs/newhand_live_proposal.md, option A): an added hand from the sim root's KITE registry (make_kite_hands.py), or None."""
    p = Path(kite_root) / "experiment" / "conf" / "nh_hands_registry.json"
    return json.loads(p.read_text()).get(str(manip)) if p.exists() else None


def hand_bank(runtime, kite_root, device="cpu"):
    """RobotBank with the one hand KITE's runtime drives, in KITE's action order. Returns (bank, desc, joint names, expand):
    expand is None for Barrett / Wuji / Allegro (unchanged path); for an NH hand it maps the bank's independent coordinates
    (the offline guard's, mimic parsed) to KITE's action vector (every joint, mimic children included)."""
    from getkite.decoder.robots import RobotBank, urdf_desc

    manip = str(runtime.low_level_manipulator)
    nh = nh_entry(kite_root, manip)
    if manip not in HANDS and nh is None:
        raise ValueError(f"No J1 hand description for KITE manipulator {manip!r}; known: {sorted(HANDS)}")
    root = Path(kite_root).resolve()
    if nh is not None and nh.get("kind") == "leap":  # NH stage 2b: a held-out LEAP body; the bank is the offline pool's (leap_desc)
        from getkite.decoder.robots import RobotBank, leap_desc
        urdf, hd, rm = root / f"assets/spider_robots/nh_{nh['hand']}/{nh['hand']}_right_extended.urdf", root / nh["hand_dir"], runtime.robot_model
        if Path(rm.robot_path).resolve() != urdf:
            raise ValueError(f"KITE loads {rm.robot_path} for {manip}, expected {urdf}")
        names = rm.pk_chain.get_joint_parameter_names()
        if names[:6] != VIRTUAL or len(names) != runtime.local_dof:
            raise ValueError(f"Unexpected KITE action order: {names}")
        desc = leap_desc(hd); full = list(names[6:])
        if sorted(desc.coords) != sorted(full):
            raise ValueError(f"{manip}: bank coordinates {desc.coords} do not map onto KITE's joints {full}")
        expand = {"idx": [full.index(c) for c in desc.coords], "couplings": [], "n_full": len(full),
                  "bank_template": str(hd / "template.npz"), "hand_dir": str(hd)}
        return RobotBank([desc], device=device, surface_sampling="hand_frame"), desc, names, expand
    if nh is not None:
        urdf, template = root / f"assets/spider_robots/nh_{nh['hand']}/{nh['hand']}_right_extended.urdf", root / nh["template"]
    else:
        urdf, template = (root / p for p in HANDS[manip])
    rm = runtime.robot_model
    if nh is not None:  # NH: KITE's robot model on our URDF; the bank on our adapter template (KITE's own artifact unused by J1)
        if Path(rm.robot_path).resolve() != urdf or not template.exists():
            raise ValueError(f"KITE loads {rm.robot_path} for {manip}, expected {urdf} (template {template})")
    elif Path(rm.robot_path).resolve() != urdf or Path(rm.surface_artifact_path).resolve() != template:
        raise ValueError(f"KITE loads {rm.robot_path} / {rm.surface_artifact_path} for {manip}, expected {urdf} / {template}")
    if len(list(getattr(rm, "fixed_zero_joint_indices", None) or [])):
        raise ValueError(f"{manip}: KITE fixes joints {rm.fixed_zero_joint_indices}; not handled")
    names = rm.pk_chain.get_joint_parameter_names()
    if names[:6] != VIRTUAL or len(names) != runtime.local_dof:
        raise ValueError(f"Unexpected KITE action order: {names}")
    if nh is not None:  # NH: independent coordinates; KITE's runtime keeps every joint (it never parses <mimic>)
        desc = urdf_desc(urdf, template, manip, manip, ignore_mimic=False)
        full = list(names[6:])
        if not set(desc.coords) <= set(full) or len(full) != len(set(full)):
            raise ValueError(f"{manip}: bank coordinates {desc.coords} do not map onto KITE's joints {full}")
        cpl = [(full.index(j.name), full.index(j.mimic[0]), float(j.mimic[1]), float(j.mimic[2])) for j in desc.joints if j.mimic is not None]
        if any(p not in [full.index(c) for c in desc.coords] for _, p, _, _ in cpl):
            raise ValueError(f"{manip}: a coupling's source is not an independent coordinate")
        expand = {"idx": [full.index(c) for c in desc.coords], "couplings": cpl, "n_full": len(full), "bank_template": str(template)}
        return RobotBank([desc], device=device, surface_sampling="hand_frame"), desc, names, expand
    desc = urdf_desc(urdf, template, manip, manip, coords=names[6:], ignore_mimic=True)
    if any(j.mimic is not None for j in desc.joints):
        raise ValueError("mimic joints must be ignored, as in KITE's robot model")
    return RobotBank([desc], device=device, surface_sampling="hand_frame"), desc, names, None


def expand_fingers(fingers, expand):
    """NH: independent finger coordinates (N, n) -> KITE's full finger vector (N, n_full): child = offset + multiplier x parent."""
    full = np.zeros((len(fingers), expand["n_full"]), dtype=np.float64)
    full[:, expand["idx"]] = np.asarray(fingers, dtype=np.float64)
    for c, s, mult, off in expand["couplings"]:
        full[:, c] = off + mult * full[:, s]
    return full


class J1RolloutAdapter:
    def __init__(self, runtime, checkpoint, kite_root):
        from getkite.decoder.canonical import CanonicalFrame
        from getkite.decoder.get_scratch import ScratchConfig
        from getkite.decoder.joint_contact_get import JointContactGET
        from getkite.decoder.robots import J_MAX
        from getkite.decoder.spatial_bridge import SetBridgeConfig

        if runtime.non_contact_enabled:
            raise ValueError("J1 decoders do not implement KITE's non-contact stream")
        self.device = runtime.device
        ck = torch.load(checkpoint, map_location=self.device, weights_only=False)
        if ck["kind"] != "joint_contact_get" or ck["config"].get("surface_sampling") != "hand_frame":
            raise ValueError("Expected a J1 checkpoint with hand_frame sampling")
        self.model = JointContactGET(ScratchConfig.from_dict(ck["model_config"]),
                                     SetBridgeConfig(**ck["set_config"])).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.decoder.amp = False
        self.model.eval().requires_grad_(False)
        if ck["config"].get("canonical_frame"):
            self.model = CanonicalFrame(self.model, origin=bool(ck["config"].get("canonical_origin"))).eval()
        self.bank, desc, names, self.expand = hand_bank(runtime, kite_root, self.device)
        self.width, self.nj = J_MAX, len(desc.coords)
        self.rows = []
        self.meta = {
            "decoder": "J1", "manipulator": str(runtime.low_level_manipulator),
            "urdf": str(runtime.robot_model.robot_path), "surface_template": str(runtime.robot_model.surface_artifact_path),
            "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            "checkpoint_step": ck.get("step"), "joint_order": names,
            "mimic": ("ignored (KITE's robot model never parses <mimic>)" if self.expand is None else
                      f"NH: decoder in independent coordinates; couplings expanded for the sim (child = offset + multiplier x parent): "
                      f"{[(names[6 + c], names[6 + s], m, o) for c, s, m, o in self.expand['couplings']]}"),
            "intent": "KITE saved oracle latent, unmodified",
            "frame": "KITE dataset-shifted frame; rollout restores world translation",
            "canonical_frame": bool(ck["config"].get("canonical_frame")),
            "canonical_origin": bool(ck["config"].get("canonical_origin")),  # exp-6 pre-check 2026-12-02: recorded, as the check names it
            "finger_clamping": "none in adapter; existing KITE controller unchanged",
            "fk_check": self.check_fk(runtime.robot_model),
        }
        if self.expand is not None:  # NH: what check_j1_adapter.py needs to rebuild the offline bank and map KITE's joints
            self.meta["nh_expand"] = self.expand

    def inputs(self, q):
        q = np.asarray(q, dtype=np.float32)
        n_all = self.nj if self.expand is None else self.expand["n_full"]
        if q.ndim != 2 or q.shape[1] != 6 + n_all or not np.isfinite(q).all():
            raise ValueError(f"Invalid robot state: shape {q.shape}")
        qc = torch.zeros((len(q), self.width), device=self.device)
        if self.expand is None:
            qc[:, :self.nj] = torch.as_tensor(q[:, 6:], device=self.device)
        else:  # NH: the state's independent coordinates (coupling sources read as parents)
            qc[:, :self.nj] = torch.as_tensor(q[:, 6:][:, self.expand["idx"]], device=self.device)
        r = torch.zeros(len(q), dtype=torch.long, device=self.device)
        R = torch.as_tensor(wrist_matrix(q), dtype=torch.float32, device=self.device)
        t = torch.as_tensor(q[:, :3], device=self.device)
        return r, qc, R, t

    @torch.no_grad()
    def check_fk(self, robot):
        """Janice's guard, unchanged: all 4096 surface points/normals against KITE's independent FK."""
        rng = np.random.default_rng(27)
        lo, hi = map(np.asarray, robot.pk_chain.get_joint_limits())
        q = rng.uniform(lo, hi, size=(8, len(lo))).astype(np.float32)
        q[:, :3] = rng.uniform(-0.3, 0.3, size=(8, 3))
        q[:, 3:6] = rng.uniform(-2.8, 2.8, size=(8, 3))
        if self.expand is not None and self.expand["couplings"]:  # NH: coupled poses (KITE's FK takes every joint)
            q[:, 6:] = expand_fingers(q[:, 6:][:, self.expand["idx"]], self.expand).astype(np.float32)
        r, qc, R, t = self.inputs(q)
        RR, tt = self.bank.fk(r, self.bank.expand(r, qc), R, t)
        desc = self.bank.descs[0]
        idx = torch.arange(len(desc.tpl_pos), device=self.device).expand(len(q), -1)
        p, n = self.bank.points(r, RR, tt, idx)
        frames = robot.pk_chain.forward_kinematics(torch.as_tensor(q, device=self.device))
        expected_p, expected_n = np.zeros(p.shape), np.zeros(n.shape)
        for i, name in enumerate(desc.tpl_link_names):
            mask = desc.tpl_link == i
            if not mask.any():
                continue
            T = frames[name].get_matrix().cpu().numpy()
            expected_p[:, mask] = np.einsum("bij,pj->bpi", T[:, :3, :3], desc.tpl_pos[mask]) + T[:, None, :3, 3]
            expected_n[:, mask] = np.einsum("bij,pj->bpi", T[:, :3, :3], desc.tpl_normal[mask])
        ep = float(np.abs(p.cpu().numpy() - expected_p).max())
        en = float(np.abs(n.cpu().numpy() - expected_n).max())
        if ep > 2e-5 or en > 2e-5:
            raise ValueError(f"KITE/J1 geometry mismatch: position={ep}, normal={en}")
        return {"poses": len(q), "points_per_pose": len(desc.tpl_pos),
                "max_position_component_error_m": ep, "max_normal_component_error": en}

    @torch.inference_mode()
    def predict(self, *, runtime, latent_action, q_prev_shifted, seed):
        q = np.asarray(q_prev_shifted, dtype=np.float32)
        z = np.asarray(latent_action, dtype=np.float32).reshape(1, -1)
        if z.shape != (1, 256) or len(q) != 1 or not np.isfinite(z).all():
            raise ValueError("Expected one finite 256-dimensional oracle latent")
        r, qc, R, t = self.inputs(q)
        out = self.model(self.bank, r, qc, R, t, torch.as_tensor(z, device=self.device))
        rot = out["R"].cpu().numpy()
        result = np.concatenate((out["t"].cpu().numpy(), nearby_euler(rot, q[:, 3:6]),
                                 out["qc"][:, :self.nj].cpu().numpy()), axis=1).astype(np.float32)
        if self.expand is not None:  # NH: KITE's full joint vector (couplings expanded; identity order for uncoupled hands)
            result = np.concatenate((result[:, :6], expand_fingers(result[:, 6:], self.expand)), axis=1).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("J1 decoder returned a non-finite action")
        err = float(np.abs(wrist_matrix(result) - rot).max())
        if err > 2e-5:
            raise ValueError(f"Output rotation conversion error: {err}")
        self.rows.append((q.copy(), result.copy(), z.copy(), err))
        return result

    def save(self, out, calls_per_step=1, step_ms=()):
        """One row per completed control prediction in j1_actions.npz (q_before = the measured state given to the
        first inner call, q_pred = the last inner call's prediction, which is what the simulator received); with
        calls_per_step > 1 every inner call is also in j1_refinement.npz (as Janice's cf3e_refinement.npz)."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.meta["decoder_calls"] = len(self.rows)
        self.meta["calls_per_control_step"] = int(calls_per_step)
        self.meta["completed_control_predictions"] = len(self.rows) // calls_per_step
        if calls_per_step > 1:
            self.meta["refinement"] = ("same intent; each inner call starts from previous prediction; "
                                       "physics advances only after final call (cf3e-evaluation 1baedf7 semantics)")
        ms = np.asarray(step_ms, dtype=np.float64)
        if len(ms):
            self.meta["decoder_ms_per_control_step"] = {"n": int(len(ms)), "mean": float(ms.mean()),
                                                        "median": float(np.median(ms)), "max": float(ms.max())}
            np.save(out / "j1_step_ms.npy", ms)
        if self.rows:
            n = len(self.rows) // calls_per_step * calls_per_step
            complete = self.rows[:n]
            if not complete:
                raise ValueError("No complete control prediction to save")
            first, last = complete[::calls_per_step], complete[calls_per_step - 1::calls_per_step]
            np.savez_compressed(out / "j1_actions.npz",
                                q_before=np.concatenate([x[0] for x in first]),
                                q_pred=np.concatenate([x[1] for x in last]),
                                intent=np.concatenate([x[2] for x in first]),
                                rotation_error=np.array([x[3] for x in complete]).reshape(-1, calls_per_step).max(1))
            if calls_per_step > 1:
                np.savez_compressed(out / "j1_refinement.npz",
                                    control_step=np.arange(len(self.rows)) // calls_per_step,
                                    call_in_step=np.arange(len(self.rows)) % calls_per_step,
                                    q_before=np.concatenate([x[0] for x in self.rows]),
                                    q_pred=np.concatenate([x[1] for x in self.rows]),
                                    intent=np.concatenate([x[2] for x in self.rows]))
        (out / "j1_adapter.json").write_text(json.dumps(self.meta, indent=2) + "\n")


class StepGain:
    """Step-gain wrapper (probe A; evaluation only), applied to the command the simulator receives.

    Translation and finger joints: q_out = q_in + alpha * (q_pred - q_in); wrist rotation:
    R_out = R_in exp(alpha_wrist log(R_in^T R_pred)), written back as XYZ Euler angles nearest q_pred's (nearby_euler).
    alpha_wrist applies to translation + rotation, alpha_fingers to the finger joints. q_in = the measured state given to
    the decoder (KITE's dataset-shifted frame, as q_pred; a difference, so the frame shift cancels).
    Clamping: a gained finger joint is clamped to KITE's joint limits widened to include the decoder's own command
    (lo' = min(lo, q_pred), hi' = max(hi, q_pred)), so the gain never pushes a joint past its limit further than the
    unwrapped decoder did, and alpha = 1 is the identity. Every clamped coordinate is counted.
    A group with alpha == 1 is copied from q_pred unchanged (bit-for-bit; checked by check_step_gain_identity.py).
    """

    def __init__(self, alpha_wrist=1.0, alpha_fingers=1.0, lo=None, hi=None):
        self.aw, self.af = float(alpha_wrist), float(alpha_fingers)
        if not (self.aw > 0 and self.af > 0):
            raise ValueError("alphas must be positive")
        self.lo, self.hi = (None if lo is None else np.asarray(lo, np.float64)), (None if hi is None else np.asarray(hi, np.float64))
        self.rows = []  # (q_in, q_pred, q_cmd, n_clamped, n_pred_outside_limits)

    @property
    def identity(self):
        return self.aw == 1.0 and self.af == 1.0

    def __call__(self, q_in, q_pred):
        q_in, q_pred = np.asarray(q_in, np.float32), np.asarray(q_pred, np.float32)
        out = q_pred.copy()
        n_clamp = n_out = 0
        if self.aw != 1.0:
            a, b = q_in.astype(np.float64), q_pred.astype(np.float64)
            out[:, :3] = a[:, :3] + self.aw * (b[:, :3] - a[:, :3])
            Ri, Rp = wrist_matrix(a), wrist_matrix(b)
            rv = Rotation.from_matrix(np.einsum("bji,bjk->bik", Ri, Rp)).as_rotvec()
            Ro = np.einsum("bij,bjk->bik", Ri, Rotation.from_rotvec(self.aw * rv).as_matrix())
            out[:, 3:6] = nearby_euler(Ro, b[:, 3:6])
        if self.lo is not None:
            n_out = int(((q_pred[:, 6:] < self.lo) | (q_pred[:, 6:] > self.hi)).sum())
        if self.af != 1.0:
            a, b = q_in[:, 6:].astype(np.float64), q_pred[:, 6:].astype(np.float64)
            f = a + self.af * (b - a)
            if self.lo is not None:
                lo, hi = np.minimum(self.lo, b), np.maximum(self.hi, b)
                n_clamp = int(((f < lo) | (f > hi)).sum())
                f = np.clip(f, lo, hi)
            out[:, 6:] = f
        if not np.isfinite(out).all():
            raise ValueError("step gain produced a non-finite command")
        self.rows.append((q_in.copy(), q_pred.copy(), out.copy(), n_clamp, n_out))
        return out

    def save(self, out, n_finger):
        out = Path(out)
        if not self.rows:
            return {"alpha_wrist": self.aw, "alpha_fingers": self.af, "steps": 0}
        np.savez_compressed(out / "j1_gain.npz", q_in=np.concatenate([r[0] for r in self.rows]),
                            q_pred=np.concatenate([r[1] for r in self.rows]), q_cmd=np.concatenate([r[2] for r in self.rows]),
                            n_clamped=np.array([r[3] for r in self.rows]), n_pred_outside_limits=np.array([r[4] for r in self.rows]))
        n = len(self.rows); c = sum(r[3] for r in self.rows)
        return {"alpha_wrist": self.aw, "alpha_fingers": self.af, "steps": n, "clamped_coords": int(c),
                "clamp_rate_per_finger_coord": c / (n * n_finger), "steps_with_clamp": int(sum(r[3] > 0 for r in self.rows)),
                "pred_outside_limits_coords": int(sum(r[4] for r in self.rows)),
                "limits": "KITE robot_model.pk_chain joint limits, widened to include q_pred (see StepGain)"}


# Press probe (probe B; docs/press_probe_proposal.md): probe A's flexion joints (q index incl. the 6 wrist coords; closing =
# increasing angle on every one) and how a joint name maps to its finger, per KITE manipulator.
PRESS_FLEX = {"barrett": [6, 7, 9, 10, 12, 13], "wujihand_right": [10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 8, 9]}
PRESS_FINGER_RE = {"barrett": r"^bh_j(\d)\d_joint$", "wujihand_right": r"^right_finger(\d)_joint\d$"}


class Press:
    """Run-time post-contact finger press (probe B; evaluation only; default off).

    Contact is read from the simulator state BEFORE the command: after every env.step, the fingers with a MuJoCo contact
    of dist <= 0 between one of their link geoms (any body below the finger's first joint, fingertip pads included) and
    the object (the same contact test as execution_trace.object_contacts_at_step_end) are stored; the next command (the
    next control step's prediction) is pressed for those fingers only. So the first command that can be pressed is the
    one right after the first step that ENDED in finger-object contact (t0, the touch-to-close metric's first touch).
    For each probe-A flexion joint j of a touching finger: q_cmd[j] = min(q_pred[j] + P * (hi_j - lo_j), max(hi_j, q_pred[j]))
    with lo / hi = the MuJoCo joint range: closing direction, never above the limit (a command already above it is left
    as is, never lowered). Wrist, other joints, non-touching fingers and commands before any finger contact are copied
    unchanged. Rows in j1_press.npz; summary in j1_adapter.json["press"]."""

    def __init__(self, frac, manip, coord_names):
        if manip not in PRESS_FLEX:
            raise ValueError(f"--press-frac supports {sorted(PRESS_FLEX)}, not {manip!r}")
        import re
        self.frac, self.manip, self.coord_names = float(frac), manip, list(coord_names)
        self.flex = np.asarray(PRESS_FLEX[manip])
        self.finger_of = {int(j): int(re.match(PRESS_FINGER_RE[manip], self.coord_names[j]).group(1)) for j in self.flex}
        self.fingers = sorted(set(self.finger_of.values()))
        self.bound = False; self.touch = frozenset(); self.n_steps = 0; self.t0_step = None; self.rows = []
        self.lo = self.hi = None

    def bind(self, env):
        import re
        import mujoco
        m = env.model; side = env.robot.side("right")
        qids = np.concatenate((side.arm_qpos_indices, side.hand_qpos_indices))
        joints = [int(np.flatnonzero(m.jnt_qposadr == adr)[0]) for adr in qids]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        if names[6:] != self.coord_names[6:]:
            raise ValueError(f"press: simulator joints {names[6:]} != decoder coordinates {self.coord_names[6:]}")
        rng = m.jnt_range[joints].astype(np.float64); self.lo, self.hi = rng[:, 0], rng[:, 1]
        root_of = {}  # finger -> its first joint's body (the shallowest joint body of that finger)
        depth = lambda b: 0 if b == 0 else 1 + depth(int(m.body_parentid[b]))  # noqa: E731
        for j in range(6, len(joints)):
            mt = re.match(PRESS_FINGER_RE[self.manip], names[j])
            if mt:
                f, b = int(mt.group(1)), int(m.jnt_bodyid[joints[j]])
                if f not in root_of or depth(b) < depth(root_of[f]):
                    root_of[f] = b
        self.body_finger = {}
        for b in range(m.nbody):
            x = b
            while x != 0 and x not in root_of.values():
                x = int(m.body_parentid[x])
            if x != 0:
                self.body_finger[b] = next(f for f, r in root_of.items() if r == x)
        self.robot_roots = set(m.body_rootid[m.jnt_bodyid[joints]].tolist())
        self.object_root = int(m.body_rootid[m.body("task_object").id])
        self.bound = True

    def after_step(self, env):
        if not self.bound:
            self.bind(env)
        m, d = env.model, env.data; touch = set()
        for c in d.contact[:d.ncon]:
            if c.dist > 0:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for b, o in ((b1, b2), (b2, b1)):
                if int(m.body_rootid[o]) == self.object_root and int(m.body_rootid[b]) in self.robot_roots and b in self.body_finger:
                    touch.add(self.body_finger[b])
        self.touch = frozenset(touch)
        if touch and self.t0_step is None:
            self.t0_step = self.n_steps
        self.n_steps += 1

    def __call__(self, q_pred):
        q_pred = np.asarray(q_pred, np.float32)
        if len(self.rows) != self.n_steps:
            raise RuntimeError(f"press: {len(self.rows)} commands vs {self.n_steps} simulator steps (expects 1 command per step)")
        out = q_pred.copy(); pressed = np.zeros(len(PRESS_FLEX[self.manip]), bool); clamped = 0
        if self.touch:
            for k, j in enumerate(self.flex):
                if self.finger_of[j] in self.touch:
                    b = float(q_pred[0, j]); v = b + self.frac * (self.hi[j] - self.lo[j]); cap = max(self.hi[j], b)
                    clamped += int(v > cap); out[0, j] = min(v, cap); pressed[k] = True
        self.rows.append((q_pred.copy(), out.copy(), pressed, np.array([f in self.touch for f in self.fingers]), clamped))
        return out

    def save(self, out):
        fing = self.fingers
        s = {"press_frac": self.frac, "flex_q_indices": [int(x) for x in PRESS_FLEX[self.manip]], "fingers": fing,
             "contact_rule": "finger link geom - object MuJoCo contacts with dist <= 0 at the end of the PREVIOUS control step "
                             "(state before the command); the first pressable command follows the first step that ended in finger contact",
             "limits": "MuJoCo joint range; q_cmd = min(q_pred + P * range, max(hi, q_pred))",
             "first_finger_contact_step": self.t0_step, "commands": len(self.rows),
             "commands_pressed": int(sum(r[2].any() for r in self.rows)), "joint_presses": int(sum(r[2].sum() for r in self.rows)),
             "clamped_presses": int(sum(r[4] for r in self.rows))}
        if self.rows:
            np.savez_compressed(Path(out) / "j1_press.npz", q_pred=np.concatenate([r[0] for r in self.rows]),
                                q_cmd=np.concatenate([r[1] for r in self.rows]), pressed=np.stack([r[2] for r in self.rows]),
                                finger_touch=np.stack([r[3] for r in self.rows]), fingers=np.asarray(fing),
                                flex_q_indices=np.asarray(PRESS_FLEX[self.manip]), clamped=np.array([r[4] for r in self.rows]),
                                lo=self.lo if self.lo is not None else np.zeros(0), hi=self.hi if self.hi is not None else np.zeros(0))
        return s


def refine_prediction(adapter, calls_per_step, **kwargs):
    """Janice's refine_prediction (cf3e-evaluation 1baedf7, src/getkite/cf3e_rollout.py), restated: the same intent
    for every inner call, each inner call starts from the previous prediction, only the last prediction is returned
    (to the simulator); there is no physics between inner calls."""
    if calls_per_step not in (1, 2, 3):
        raise ValueError("Supported diagnostic call counts are 1, 2 and 3")
    current = dict(kwargs)
    for _ in range(calls_per_step):
        result = adapter.predict(**current)
        current["q_prev_shifted"] = result
    return result


def run_j1_rollout(args, checkpoint, out, calls_per_step=1, alpha_wrist=1.0, alpha_fingers=1.0, press_frac=None):
    """Janice's run_cf3e_rollout with J1RolloutAdapter: KITE's Hydra entry point with a scoped prediction swap.
    calls_per_step (1, default / 2 / 3): refine_prediction above; the wall time of each control step's decoder calls
    is saved (j1_step_ms.npy, j1_adapter.json). alpha_wrist / alpha_fingers: StepGain on the command sent to the
    simulator (default 1 = off; j1_gain.npz and meta["step_gain"] whenever a wrapper is requested).
    press_frac (probe B; None = not requested, the code path of before; 0 = off, recorded as meta["press_frac"] 0;
    > 0: Press above, applied to the command after any step gain; j1_press.npz and meta["press"])."""
    if calls_per_step not in (1, 2, 3):
        raise ValueError("Supported diagnostic call counts are 1, 2 and 3")
    import time
    step_ms = []
    from getkite.kite_bridge import add_kite_to_path
    root = add_kite_to_path()
    from experiment import rollout_gt_contacts as rollout

    original_load = rollout._load_online_low_level_runtime
    original_predict = rollout._predict_low_level_q_from_saved_latent
    original_cloud = rollout._predict_low_level_q_batch
    adapter = None
    gain = None
    # J1_STEP_GAIN_FORCE=1 routes alpha = 1 through the wrapper too (check_step_gain_identity.py)
    use_gain = os.environ.get("J1_STEP_GAIN_FORCE") == "1" or alpha_wrist != 1.0 or alpha_fingers != 1.0
    if press_frac is not None and not (0.0 <= float(press_frac) < 1.0):
        raise ValueError("press_frac must be in [0, 1)")
    use_press = press_frac is not None and float(press_frac) > 0.0
    press = None

    def load(**kwargs):
        nonlocal adapter, gain, press
        runtime = original_load(**kwargs)
        adapter = J1RolloutAdapter(runtime, checkpoint, root)
        if use_gain:
            lo, hi = map(np.asarray, runtime.robot_model.pk_chain.get_joint_limits())
            gain = StepGain(alpha_wrist, alpha_fingers, lo[6:], hi[6:])
        if use_press:
            press = Press(press_frac, str(runtime.low_level_manipulator), runtime.robot_model.pk_chain.get_joint_parameter_names())
        return runtime

    def predict(**kwargs):
        if adapter is None:
            raise RuntimeError("J1 adapter was not initialized")
        t0 = time.perf_counter()
        result = refine_prediction(adapter, calls_per_step, **kwargs)
        if gain is not None:
            result = gain(kwargs["q_prev_shifted"], result)
        if press is not None:
            result = press(result)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        return result

    def unsupported_cloud(**kwargs):
        raise ValueError("Use online_rollout.contact_input=latent for this J1 adapter")

    config_name = next(a.split("=", 1)[1] for a in args if a.startswith("--config-name="))
    env_cls = env_step = None
    if use_press:  # the simulator state after each control step, for the next command (wraps any ExecutionTrace patch)
        from experiment.tabletop_sim.env import TabletopManipulationEnv as env_cls
        env_step = env_cls.step

        def stepped(env, action, *a, **k):
            result = env_step(env, action, *a, **k)
            if press is not None:
                press.after_step(env)
            return result
        env_cls.step = stepped
    old_cwd, old_argv = Path.cwd(), sys.argv
    rollout._load_online_low_level_runtime = load
    rollout._predict_low_level_q_from_saved_latent = predict
    rollout._predict_low_level_q_batch = unsupported_cloud
    try:
        os.chdir(root)
        sys.argv = [str(root / "experiment/rollout_gt_contacts.py"), *args]
        try:
            import hydra  # KITE's relative conf directory is not an importable Python package.
            entry = hydra.main(version_base="1.2", config_path=str(root / "experiment/conf"),
                               config_name=config_name)(rollout.main.__wrapped__)
            entry()
        except SystemExit as exc:
            return int(exc.code or 0)
        return 0
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        rollout._load_online_low_level_runtime = original_load
        rollout._predict_low_level_q_from_saved_latent = original_predict
        rollout._predict_low_level_q_batch = original_cloud
        if env_cls is not None:
            env_cls.step = env_step
        if adapter is not None:
            if press_frac is not None:
                adapter.meta["press_frac"] = float(press_frac)
            if press is not None:
                adapter.meta["press"] = press.save(out)
            if gain is not None:
                adapter.meta["step_gain"] = gain.save(out, adapter.nj if adapter.expand is None else adapter.expand["n_full"])
            adapter.save(out, calls_per_step, step_ms)
