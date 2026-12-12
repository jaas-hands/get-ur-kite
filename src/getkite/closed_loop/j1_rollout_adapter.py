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


def urdf_same_structure(a, b):
    """NH Part C (docs/nh2_live_plan.md, Simon 2026-12-08): KITE's robot model swaps any robot whose name contains "shadow" for
    a generated <stem>_nobase.urdf (forearm link removed; robot_model.ensure_base_removed_asset). Our Shadow URDF has no forearm,
    so that copy must be structurally identical: the same links (full XML of each) and joints (type, parent, child, origin, axis,
    limit, mimic). Only then is it accepted in place of ours."""
    import xml.etree.ElementTree as ET

    def canon(p):
        r = ET.parse(p).getroot()
        links = sorted((l.get("name"), ET.tostring(l)) for l in r.findall("link"))
        joints = sorted(ET.tostring(j) for j in r.findall("joint"))
        return links, joints
    return canon(a) == canon(b)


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
    if nh is not None:  # LEAP hands (docs/leap_live_plan.md): the bank is the dataset description the decoders were trained on
        urdf = root / f"assets/spider_robots/nh_{nh['hand']}/{nh['hand']}_right_extended.urdf"
        template = root / nh["leap_hand_dir"] / "template.npz" if nh.get("leap_hand_dir") else root / nh["template"]
    else:
        urdf, template = (root / p for p in HANDS[manip])
    rm = runtime.robot_model
    if nh is not None:  # NH: KITE's robot model on our URDF; the bank on our adapter template (KITE's own artifact unused by J1)
        kite_urdf = Path(rm.robot_path).resolve()
        if kite_urdf != urdf and not (kite_urdf == urdf.with_name(f"{urdf.stem}_nobase.urdf") and urdf_same_structure(kite_urdf, urdf)):
            raise ValueError(f"KITE loads {rm.robot_path} for {manip}, expected {urdf} (template {template})")
        if not template.exists():
            raise ValueError(f"{manip}: template {template} missing")
    elif Path(rm.robot_path).resolve() != urdf or Path(rm.surface_artifact_path).resolve() != template:
        raise ValueError(f"KITE loads {rm.robot_path} / {rm.surface_artifact_path} for {manip}, expected {urdf} / {template}")
    if len(list(getattr(rm, "fixed_zero_joint_indices", None) or [])):
        raise ValueError(f"{manip}: KITE fixes joints {rm.fixed_zero_joint_indices}; not handled")
    names = rm.pk_chain.get_joint_parameter_names()
    if names[:6] != VIRTUAL or len(names) != runtime.local_dof:
        raise ValueError(f"Unexpected KITE action order: {names}")
    if nh is not None:  # NH: independent coordinates; KITE's runtime keeps every joint (it never parses <mimic>)
        if nh.get("leap_hand_dir"):  # LEAP: leap_desc (locked joints fixed; the dataset's surface sampling), as in training
            from getkite.decoder.robots import leap_desc
            desc = leap_desc(root / nh["leap_hand_dir"])
        else:
            desc = urdf_desc(urdf, template, manip, manip, ignore_mimic=False)
        full = list(names[6:])
        if not set(desc.coords) <= set(full) or len(full) != len(set(full)):
            raise ValueError(f"{manip}: bank coordinates {desc.coords} do not map onto KITE's joints {full}")
        cpl = [(full.index(j.name), full.index(j.mimic[0]), float(j.mimic[1]), float(j.mimic[2])) for j in desc.joints if j.mimic is not None]
        if any(p not in [full.index(c) for c in desc.coords] for _, p, _, _ in cpl):
            raise ValueError(f"{manip}: a coupling's source is not an independent coordinate")
        expand = {"idx": [full.index(c) for c in desc.coords], "couplings": cpl, "n_full": len(full), "bank_template": str(template),
                  "bank_urdf": str(urdf), "kite_urdf": str(kite_urdf), "kite_urdf_is_nobase_copy": kite_urdf != urdf}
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
            "urdf": str(self.expand["bank_urdf"]) if self.expand is not None else str(runtime.robot_model.robot_path),
            "kite_urdf": str(runtime.robot_model.robot_path), "surface_template": str(runtime.robot_model.surface_artifact_path),
            "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            "checkpoint_step": ck.get("step"), "joint_order": names,
            "mimic": ("ignored (KITE's robot model never parses <mimic>)" if self.expand is None else
                      f"NH: decoder in independent coordinates; couplings expanded for the sim (child = offset + multiplier x parent): "
                      f"{[(names[6 + c], names[6 + s], m, o) for c, s, m, o in self.expand['couplings']]}"),
            "intent": "KITE saved oracle latent, unmodified",
            "frame": "KITE dataset-shifted frame; rollout restores world translation",
            "canonical_frame": bool(ck["config"].get("canonical_frame")),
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


def run_j1_rollout(args, checkpoint, out, calls_per_step=1, alpha_wrist=1.0, alpha_fingers=1.0):
    """Janice's run_cf3e_rollout with J1RolloutAdapter: KITE's Hydra entry point with a scoped prediction swap.
    calls_per_step (1, default / 2 / 3): refine_prediction above; the wall time of each control step's decoder calls
    is saved (j1_step_ms.npy, j1_adapter.json). alpha_wrist / alpha_fingers: StepGain on the command sent to the
    simulator (default 1 = off; j1_gain.npz and meta["step_gain"] whenever a wrapper is requested)."""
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

    def load(**kwargs):
        nonlocal adapter, gain
        runtime = original_load(**kwargs)
        from getkite.closed_loop.kite_shadow_adapter import (KIND, KIND_LEAP, KiteLeapRolloutAdapter,
                                                             KiteShadowRolloutAdapter, descriptor_kind)
        kind = descriptor_kind(checkpoint)  # KITE rows: Shadow (NH2 C), nominal LEAP (LEAP live); else a J1 checkpoint
        cls = {KIND: KiteShadowRolloutAdapter, KIND_LEAP: KiteLeapRolloutAdapter}.get(kind, J1RolloutAdapter)
        adapter = cls(runtime, checkpoint, root)
        if use_gain:
            lo, hi = map(np.asarray, runtime.robot_model.pk_chain.get_joint_limits())
            gain = StepGain(alpha_wrist, alpha_fingers, lo[6:], hi[6:])
        return runtime

    def predict(**kwargs):
        if adapter is None:
            raise RuntimeError("J1 adapter was not initialized")
        t0 = time.perf_counter()
        result = refine_prediction(adapter, calls_per_step, **kwargs)
        if gain is not None:
            result = gain(kwargs["q_prev_shifted"], result)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        return result

    def unsupported_cloud(**kwargs):
        raise ValueError("Use online_rollout.contact_input=latent for this J1 adapter")

    config_name = next(a.split("=", 1)[1] for a in args if a.startswith("--config-name="))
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
        if adapter is not None:
            if gain is not None:
                adapter.meta["step_gain"] = gain.save(out, adapter.nj if adapter.expand is None else adapter.expand["n_full"])
            adapter.save(out, calls_per_step, step_ms)
