"""KITE's decoder (B4-Shadow) as a live-sim row on Shadow (docs/nh2_live_plan.md, amendment 2026-12-11: the deferred KITE
row of Part C).

B4-Shadow is KITE's head and trunk retrained on 190k of our Shadow records (scripts/eval_new_models/kite_shadow.py train,
ψ frozen). It works in KITE's configuration of DRO-Grasp's Shadow model; the live hand is our Menagerie Shadow
(nh_shadow_right). The two are the same kinematics (stage 3a: every link within 0.08 mm, palm frames coincide), and
`ShadowKite` maps between our coordinates and KITE's configuration (the offline B4 evaluation used exactly this mapping).

This adapter is the J1 adapter with the decoder call swapped: the hand bank, the state -> (R, t, qc) mapping, the coupling
expansion back to KITE's joint vector and every output check are J1RolloutAdapter's, unchanged, so the KITE row sees the
same inputs as the GET rows. Per control step: KITE's saved oracle latent (the same ψ B4 was trained with) and the state
-> ShadowKite.to_kite -> B4 head (KiteHead.predict_kite, KITE's own hand tokens) -> ShadowKite.from_kite -> the sim's joints.

The row's "checkpoint" is a small descriptor (torch file) written by make_descriptor():
    {"kind": "kite_shadow", "base": <KITE checkpoint>, "head": <B4 best_head.pt>, "assets_dir": <KITE assets holding
     dro_urdf_robot/shadowhand>, "base_sha256", "head_sha256"}
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

from getkite.closed_loop.j1_rollout_adapter import J1RolloutAdapter, expand_fingers, hand_bank, nearby_euler, wrist_matrix

REPO = Path(__file__).resolve().parents[3]
KIND = "kite_shadow"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_descriptor(out, base, head, assets_dir):
    d = {"kind": KIND, "base": str(Path(base).resolve()), "head": str(Path(head).resolve()),
         "assets_dir": str(Path(assets_dir).resolve()), "base_sha256": _sha(base), "head_sha256": _sha(head)}
    torch.save(d, out)
    return d


def descriptor_kind(checkpoint) -> str | None:
    """'kite_shadow' for a descriptor (small file), else None (a J1 checkpoint is never opened twice)."""
    p = Path(checkpoint)
    if p.stat().st_size > 1_000_000:
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    return d.get("kind") if isinstance(d, dict) else None


def load_shadow_kite(descriptor, device):
    """ShadowKite (offline B4 mapping) with the descriptor's base checkpoint, B4 head and DRO Shadow assets; sha-checked."""
    d = torch.load(descriptor, map_location="cpu", weights_only=False)
    if d.get("kind") != KIND:
        raise ValueError(f"not a {KIND} descriptor: {descriptor}")
    for k in ("base", "head"):
        if _sha(d[k]) != d[f"{k}_sha256"]:
            raise ValueError(f"{k} file changed since the descriptor was written: {d[k]}")
    spec = importlib.util.spec_from_file_location("kite_shadow_eval", REPO / "scripts/eval_new_models/kite_shadow.py")
    ks = importlib.util.module_from_spec(spec); spec.loader.exec_module(ks)
    sk = ks.ShadowKite(d["base"], device, assets_dir=d["assets_dir"])
    sk.kh.head.load_state_dict(torch.load(d["head"], map_location="cpu", weights_only=False)["head"])
    sk.kh.head.eval().requires_grad_(False)
    return sk, d


class KiteShadowRolloutAdapter(J1RolloutAdapter):
    def __init__(self, runtime, descriptor, kite_root):
        from getkite.decoder.robots import J_MAX

        if runtime.non_contact_enabled:
            raise ValueError("The KITE-Shadow row uses KITE's saved contact latent only")
        self.device = runtime.device
        self.sk, d = load_shadow_kite(descriptor, self.device)
        self.bank, desc, names, self.expand = hand_bank(runtime, kite_root, self.device)
        self.width, self.nj = J_MAX, len(desc.coords)
        self.sk.bind(desc.coords)
        self.rows = []
        self.meta = {
            "decoder": "KITE B4-Shadow (KITE head + trunk on 190k Shadow records, via ShadowKite)",
            "manipulator": str(runtime.low_level_manipulator),
            "urdf": str(self.expand["bank_urdf"]) if self.expand is not None else str(runtime.robot_model.robot_path),
            "kite_urdf": str(runtime.robot_model.robot_path), "surface_template": str(runtime.robot_model.surface_artifact_path),
            "checkpoint": str(descriptor), "checkpoint_sha256": _sha(descriptor), "checkpoint_step": None,
            "kite_shadow": {k: d[k] for k in ("base", "head", "assets_dir", "base_sha256", "head_sha256")},
            "kite_joint_order": list(self.sk.names), "joint_order": names,
            "intent": "KITE saved oracle latent, unmodified",
            "frame": "KITE dataset-shifted frame; rollout restores world translation",
            "canonical_frame": False,
            "finger_clamping": "none in adapter; existing KITE controller unchanged",
            "fk_check": self.check_fk(runtime.robot_model),
        }
        if self.expand is not None:
            self.meta["nh_expand"] = self.expand

    @torch.inference_mode()
    def predict(self, *, runtime, latent_action, q_prev_shifted, seed):
        q = np.asarray(q_prev_shifted, dtype=np.float32)
        z = np.asarray(latent_action, dtype=np.float32).reshape(1, -1)
        if z.shape != (1, 256) or len(q) != 1 or not np.isfinite(z).all():
            raise ValueError("Expected one finite 256-dimensional oracle latent")
        r, qc, R, t = self.inputs(q)
        q_kite = self.sk.to_kite(R, t, qc).float()
        q_next = self.sk.kh.predict_kite(torch.as_tensor(z, device=self.device), q_kite)
        Rp, tp, qcp = self.sk.from_kite(q_next, self.nj)
        rot = Rp.float().cpu().numpy()
        result = np.concatenate((tp.float().cpu().numpy(), nearby_euler(rot, q[:, 3:6]), qcp.float().cpu().numpy()),
                                axis=1).astype(np.float32)
        if self.expand is not None:
            result = np.concatenate((result[:, :6], expand_fingers(result[:, 6:], self.expand)), axis=1).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("KITE-Shadow decoder returned a non-finite action")
        err = float(np.abs(wrist_matrix(result) - rot).max())
        if err > 2e-5:
            raise ValueError(f"Output rotation conversion error: {err}")
        self.rows.append((q.copy(), result.copy(), z.copy(), err))
        return result


# ------------------------------------------------------------------------------------------------ KITE on nominal LEAP
# docs/leap_live_plan.md, amendment 2026-12-12: KITE's LEAP head B0-ds (the "KITE / B0" baseline of docs/training_plan.md,
# trained on the dataset's nominal-hand examples) as a live row on the nominal LEAP hand. Same J1 adapter inputs; the frame
# and joint mapping is KiteHead's (dataset palm pose + 16 joints <-> KITE's LEAP configuration, checked to 0.11 mm in
# tests/test_kite_head.py), hand tokens = KITE's own LEAP template (KiteHead's default, the G4 evaluation's setting).
KIND_LEAP = "kite_leap"


def make_leap_descriptor(out, base, assets_dir):
    d = {"kind": KIND_LEAP, "base": str(Path(base).resolve()), "assets_dir": str(Path(assets_dir).resolve()),
         "base_sha256": _sha(base)}
    torch.save(d, out)
    return d


def load_leap_kite(descriptor, device):
    from getkite.kite_head import LEAP_NAME, KiteHead
    d = torch.load(descriptor, map_location="cpu", weights_only=False)
    if d.get("kind") != KIND_LEAP:
        raise ValueError(f"not a {KIND_LEAP} descriptor: {descriptor}")
    if _sha(d["base"]) != d["base_sha256"]:
        raise ValueError(f"base file changed since the descriptor was written: {d['base']}")
    kh = KiteHead.load(d["base"], name=LEAP_NAME, device=device, assets_dir=d["assets_dir"])
    kh.head.eval().requires_grad_(False)
    return kh, d


def leap_kite_step(kh, R, t, joints16, z):
    """One B0 call: wrist (palm) pose R (B,3,3), t (B,3) and 16 joints in dataset order -> palm pose (B,4,4), joints (B,16)."""
    from getkite.kite_head import from_kite_q, to_kite_q
    T_palm = kh.T_palm.to(kh.device)
    B = R.shape[0]
    W = torch.eye(4, dtype=torch.float64, device=kh.device).repeat(B, 1, 1)
    W[:, :3, :3], W[:, :3, 3] = R.double().to(kh.device), t.double().to(kh.device)
    q0 = to_kite_q(W, joints16.double().to(kh.device), T_palm)
    q = kh.predict_kite(torch.as_tensor(z, device=kh.device), q0.float()).double()
    return from_kite_q(q, T_palm)


class KiteLeapRolloutAdapter(J1RolloutAdapter):
    def __init__(self, runtime, descriptor, kite_root):
        from getkite.decoder.robots import J_MAX

        if runtime.non_contact_enabled:
            raise ValueError("The KITE-LEAP row uses KITE's saved contact latent only")
        self.device = runtime.device
        self.kh, d = load_leap_kite(descriptor, self.device)
        self.bank, desc, names, self.expand = hand_bank(runtime, kite_root, self.device)
        self.width, self.nj = J_MAX, len(desc.coords)
        if self.nj != 16:
            raise ValueError(f"KITE's LEAP head needs the nominal 16-joint hand, got {self.nj} coordinates")
        self.rows = []
        self.meta = {
            "decoder": "KITE B0-ds (KITE's LEAP head, dataset nominal hand), via KiteHead's LEAP mapping",
            "manipulator": str(runtime.low_level_manipulator),
            "urdf": str(self.expand["bank_urdf"]) if self.expand is not None else str(runtime.robot_model.robot_path),
            "kite_urdf": str(runtime.robot_model.robot_path), "surface_template": str(runtime.robot_model.surface_artifact_path),
            "checkpoint": str(descriptor), "checkpoint_sha256": _sha(descriptor), "checkpoint_step": None,
            "kite_leap": {k: d[k] for k in ("base", "assets_dir", "base_sha256")},
            "coords": list(desc.coords), "kite_joint_order": list(self.kh.robot.pk_chain.get_joint_parameter_names()),
            "joint_order": names, "intent": "KITE saved oracle latent, unmodified",
            "frame": "KITE dataset-shifted frame; rollout restores world translation", "canonical_frame": False,
            "finger_clamping": "none in adapter; existing KITE controller unchanged",
            "fk_check": self.check_fk(runtime.robot_model),
        }
        if self.expand is not None:
            self.meta["nh_expand"] = self.expand

    @torch.inference_mode()
    def predict(self, *, runtime, latent_action, q_prev_shifted, seed):
        q = np.asarray(q_prev_shifted, dtype=np.float32)
        z = np.asarray(latent_action, dtype=np.float32).reshape(1, -1)
        if z.shape != (1, 256) or len(q) != 1 or not np.isfinite(z).all():
            raise ValueError("Expected one finite 256-dimensional oracle latent")
        r, qc, R, t = self.inputs(q)
        wrist, joints = leap_kite_step(self.kh, R, t, qc[:, :16], z)
        rot = wrist[:, :3, :3].float().cpu().numpy()
        result = np.concatenate((wrist[:, :3, 3].float().cpu().numpy(), nearby_euler(rot, q[:, 3:6]),
                                 joints.float().cpu().numpy()), axis=1).astype(np.float32)
        if self.expand is not None:
            result = np.concatenate((result[:, :6], expand_fingers(result[:, 6:], self.expand)), axis=1).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("KITE-LEAP decoder returned a non-finite action")
        err = float(np.abs(wrist_matrix(result) - rot).max())
        if err > 2e-5:
            raise ValueError(f"Output rotation conversion error: {err}")
        self.rows.append((q.copy(), result.copy(), z.copy(), err))
        return result
