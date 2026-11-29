"""Offline closed-loop replay of Janice's Oracle-Intent episode 55 (Barrett, mug), evaluation only (2026-11-29).

A cheap proxy for her simulator rollout (cf3e-evaluation 00341fe, docs/EPISODE55_ANALYSIS.md), to check a decoder for the
closed-loop runaway before a full simulator run. Inputs are her per-step traces (data/janice_ep55/{kite,cf3e}_trace.npz,
from her shared "Per-step analysis" folder): per step the saved oracle intent (256), the requested contacts (world), the
dataset shift, and KITE's / CF-3e's logged states and targets.

Replay, per decoder, from KITE's logged step-0 state:
  target_k   = decoder(state_k in the dataset-shifted frame, intent_k), back to world (her adapter's conventions:
               wrist = virtual joints x y z + intrinsic XYZ Euler, joints in KITE's order, clamped to the joint limits);
  state_k+1  = state_k + alpha * (target_k - state_k): a first-order tracking model, alpha per group (wrist position,
               wrist rotation by geodesic interpolation, joints), least-squares fitted on the pre-contact steps of BOTH
               logged runs (--tracking perfect: alpha = 1);
  lag_k      = mean distance from the valid requested contacts to the nearest of the 4096 template points of the hand at
               state_k (her contact_before_mm).
Kinematic only: no object, no contact forces, so steps after first object contact (step ~36) are not meaningful; the
summary uses steps 5-35 (pregrasp + approach, after the start transient). Line: lag < 40 mm (Anushka's reading: KITE holds
~30 mm while the intents move ~24 mm per step).

Built-in checks (reported in summary.json; the replay is trusted only if they hold):
  V1 open loop: on each logged run, its own decoder fed the logged state and intent reproduces the logged target
     (KITE on kite_trace; a CF-3e system whose checkpoint sha matches her adapter's on cf3e_trace);
  V2 lag metric: lag recomputed on both logged trajectories matches her per_step.csv contact_before_mm (if given);
  V3 replay: replaying KITE / CF-3e with the fitted tracking follows the logged lag (KITE steady, CF-3e running away).

    PYTHONPATH=src python scripts/decoder/closed_loop/replay_ep55.py --out '${GETKITE_RUNS}/replay_ep55_cf3h' \\
        --systems cf3e_s0='${GETKITE_RUNS}/cf3e_long_hf/best.pt' cf3htail_s0='${GETKITE_RUNS}/cf3h_tail_hf/best.pt' ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(REPO / "scripts/decoder/benchmark"))
from transfer_benchmark import load_system, paths  # noqa: E402
from getkite.decoder.handbank import kite_local_fps  # noqa: E402
from getkite.decoder.kite_reference import build_kite_bank  # noqa: E402
from getkite.decoder.robots import J_MAX, RobotBank, urdf_desc  # noqa: E402

CF3E_S0_SHA256 = "282f36ffc6945b692af0b9116c7d6534e03b04e4402cf67acc9adb4b5890060b"  # her adapter's checkpoint (cf3e_adapter.json)
WINDOW = (5, 36)  # steps 5..35: after the start transient, before the first object contact
LAG_LINE_MM = 40.0


def wrist_rot(q):
    return Rotation.from_euler("XYZ", np.asarray(q)[:, 3:6])


def nearby_euler(matrix, previous):
    """XYZ angles of `matrix` nearest `previous` (no 2 pi jumps); as her adapter (getkite.cf3e_rollout.nearby_euler)."""
    a = Rotation.from_matrix(matrix).as_euler("XYZ")
    b = np.stack((a[:, 0] + np.pi, np.pi - a[:, 1], a[:, 2] + np.pi), axis=-1)
    ch = np.stack((a, b), axis=1)
    ch += 2 * np.pi * np.round((previous[:, None] - ch) / (2 * np.pi))
    best = ((ch - previous[:, None]) ** 2).sum(-1).argmin(1)
    return ch[np.arange(len(a)), best]


class Barrett:
    def __init__(self, kite_root, joint_names, dev):
        assets = Path(kite_root) / "assets/dro_urdf_robot/barrett"
        desc = urdf_desc(assets / "model_extended.urdf", assets / "surface_template_graph_n4096_3e0ba32e061c.pt",
                         "barrett", "barrett", coords=list(joint_names[6:]), ignore_mimic=True)
        self.bank = RobotBank([desc], device=dev, surface_sampling="hand_frame")
        self.desc, self.dev, self.nj = desc, dev, len(desc.coords)
        self.fps = torch.as_tensor(kite_local_fps(desc.tpl_pos, 32), device=dev)

    def inputs(self, q):
        q = np.asarray(q, dtype=np.float32).reshape(1, -1)
        qc = torch.zeros((1, J_MAX), device=self.dev)
        qc[:, :self.nj] = torch.as_tensor(q[:, 6:], device=self.dev)
        r = torch.zeros(1, dtype=torch.long, device=self.dev)
        R = torch.as_tensor(wrist_rot(q).as_matrix(), dtype=torch.float32, device=self.dev)
        return r, qc, R, torch.as_tensor(q[:, :3], device=self.dev)

    @torch.no_grad()
    def surface(self, q_world):
        r, qc, R, t = self.inputs(q_world)
        Rs, ts = self.bank.fk(r, self.bank.expand(r, qc), R, t)
        idx = torch.arange(int(self.bank.n_points[0]), device=self.dev)[None]
        return self.bank.points(r, Rs, ts, idx)[0][0].cpu().numpy()

    def lag_mm(self, q_world, contacts, valid):
        return float(cKDTree(self.surface(q_world)).query(contacts[valid, :3])[0].mean() * 1000)


class J1Decoder:
    def __init__(self, name, ckpt, hand, dev):
        self.S = load_system(name, {"kind": "j1", "ckpt": ckpt}, dev, "hand_frame")[0]
        self.hand, self.sha = hand, hashlib.sha256(Path(ckpt).read_bytes()).hexdigest()

    @torch.no_grad()
    def __call__(self, q_shifted, z):
        r, qc, R, t = self.hand.inputs(q_shifted)
        o = self.S.model(self.hand.bank, r, qc, R, t, torch.as_tensor(z, device=self.hand.dev).reshape(1, -1).float())
        q = np.asarray(q_shifted, dtype=np.float32).reshape(1, -1)
        return np.concatenate((o["t"].cpu().numpy(), nearby_euler(o["R"].cpu().numpy(), q[:, 3:6]),
                               o["qc"][:, :self.hand.nj].cpu().numpy()), axis=1)[0]


class KiteDecoder:
    def __init__(self, kite_ckpt, kite_root, hand, dev):
        self.model, self.meta = build_kite_bank(kite_ckpt, kite_root, dev)
        self.head, self.hand, self.sha = self.model.head_for("barrett"), hand, None

    @torch.no_grad()
    def __call__(self, q_shifted, z):
        h = self.hand
        r, qc, R, t = h.inputs(q_shifted)
        Rs, ts = h.bank.fk(r, h.bank.expand(r, qc), R, t)
        hp, hn = h.bank.points(r, Rs, ts, h.fps[None])
        batch = {"q1_padded": torch.as_tensor(np.asarray(q_shifted, np.float32).reshape(1, -1), device=h.dev),
                 "hand_points_world": hp, "hand_normals_world": hn, "local_dof": torch.full((1,), 6 + h.nj, device=h.dev)}
        a = self.head.predict_action_from_contact_latent(torch.as_tensor(z, device=h.dev).reshape(1, -1).float(), batch)
        return a["action"].float().cpu().numpy()[0]


def fit_tracking(traces):
    """alpha per group from the pre-contact steps of the logged runs: after - before = alpha (target - before)."""
    num = {"xyz": 0.0, "rot": 0.0, "joints": 0.0}
    den = dict(num)
    for T in traces:
        pre = T["object_contacts_at_step_end"] == 0
        qb, qa, qt = (T[k].astype(np.float64)[pre] for k in ("q_before_world", "q_after_world", "q_target_world"))
        for g, sl in (("xyz", slice(0, 3)), ("joints", slice(6, None))):
            d, m = qt[:, sl] - qb[:, sl], qa[:, sl] - qb[:, sl]
            num[g] += float((d * m).sum()); den[g] += float((d * d).sum())
        Rb = wrist_rot(qb)
        vt, va = (Rb.inv() * wrist_rot(qt)).as_rotvec(), (Rb.inv() * wrist_rot(qa)).as_rotvec()
        num["rot"] += float((vt * va).sum()); den["rot"] += float((vt * vt).sum())
    return {g: num[g] / den[g] for g in num}


def track(q, target, alpha, limits):
    target = target.copy()
    target[6:] = np.clip(target[6:], limits[6:, 0], limits[6:, 1])
    nxt = q.copy()
    nxt[:3] = q[:3] + alpha["xyz"] * (target[:3] - q[:3])
    nxt[6:] = q[6:] + alpha["joints"] * (target[6:] - q[6:])
    Rq, Rt = wrist_rot(q[None]), wrist_rot(target[None])
    Rn = Rq * Rotation.from_rotvec(alpha["rot"] * (Rq.inv() * Rt).as_rotvec())
    nxt[3:6] = nearby_euler(Rn.as_matrix(), q[None, 3:6])[0]
    return nxt


def replay(dec, T0, hand, alpha):
    shift, n = T0["dataset_shift"].astype(np.float64), len(T0["intent"])
    q = T0["q_before_world"][0].astype(np.float64)
    rows = []
    for k in range(n):
        qs = q.copy(); qs[:3] += shift
        tgt = dec(qs, T0["intent"][k]).astype(np.float64); tgt[:3] -= shift
        lag = hand.lag_mm(q, T0["requested_contacts_world"][k], T0["contact_valid"][k])
        rows.append({"step": k, "phase": int(T0["phase"][k]), "lag_mm": round(lag, 3),
                     "requested_wrist_mm": round(float(np.linalg.norm(tgt[:3] - q[:3]) * 1000), 3)})
        q = track(q, tgt, alpha, T0["joint_limits"])
    return rows


def summarize(rows):
    w = [r for r in rows if WINDOW[0] <= r["step"] < WINDOW[1]]
    lag = np.array([r["lag_mm"] for r in w])
    over = [r["step"] for r in w if r["lag_mm"] >= LAG_LINE_MM]
    return {"window_steps": list(WINDOW), "lag_mean_mm": round(float(lag.mean()), 2), "lag_max_mm": round(float(lag.max()), 2),
            "lag_at_step_35_mm": w[-1]["lag_mm"], "steps_over_40mm": len(over), "first_step_over_40mm": over[0] if over else None,
            "holds_below_40mm": not over, "requested_wrist_mm_median": round(float(np.median([r["requested_wrist_mm"] for r in w])), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--traces", default=str(REPO / "data/janice_ep55"))
    ap.add_argument("--systems", nargs="*", default=[], help="name=checkpoint (J1 decoders)")
    ap.add_argument("--no_kite", action="store_true")
    ap.add_argument("--tracking", choices=("fitted", "perfect"), default="fitted")
    ap.add_argument("--kite_root", default="${KITE_ROOT}")
    a = ap.parse_args()
    out = Path(paths.expand(a.out)); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kite_root = paths.expand(a.kite_root)
    T = {n: dict(np.load(Path(a.traces) / f"{n}_trace.npz", allow_pickle=False)) for n in ("kite", "cf3e")}
    for k in ("intent", "requested_contacts_world", "contact_valid", "dataset_shift", "phase", "joint_names"):
        assert np.array_equal(T["kite"][k], T["cf3e"][k]), f"traces differ in {k}"  # same episode, same intents
    hand = Barrett(kite_root, T["kite"]["joint_names"], dev)
    alpha = fit_tracking(T.values()) if a.tracking == "fitted" else {"xyz": 1.0, "rot": 1.0, "joints": 1.0}
    decs = {}
    if not a.no_kite:
        decs["kite_released"] = KiteDecoder(paths.expand(f"{kite_root}/checkpoints/decoder/release.pt"), kite_root, hand, dev)
    skipped = []
    for sp in a.systems:
        n, p = sp.split("=", 1); p = paths.expand(p)
        if Path(p).exists():
            decs[n] = J1Decoder(n, p, hand, dev)
        else:
            skipped.append(f"{n}: {p}")
    S = {"_meta": {"tracking": a.tracking, "alpha": {k: round(v, 4) for k, v in alpha.items()}, "window": list(WINDOW),
                   "lag_line_mm": LAG_LINE_MM, "skipped": skipped, "systems": list(decs)}}
    # V1: open-loop reproduction of each logged run by its own decoder
    V1 = {}
    for trace, pick in (("kite", lambda n, d: n == "kite_released"), ("cf3e", lambda n, d: d.sha == CF3E_S0_SHA256)):
        for n, d in decs.items():
            if not pick(n, d):
                continue
            Tr, err_mm, err_j = T[trace], [], []
            for k in range(len(Tr["intent"])):
                tgt = d(Tr["q_before"][k].astype(np.float64), Tr["intent"][k])
                err_mm.append(float(np.linalg.norm(tgt[:3] - Tr["q_pred"][k, :3]) * 1000))
                err_j.append(float(np.abs(tgt[6:] - Tr["q_pred"][k, 6:]).max()))
            V1[f"{n}_on_{trace}_trace"] = {"max_wrist_mm": round(max(err_mm), 4), "max_joint_rad": round(max(err_j), 5)}
    S["V1_open_loop_reproduction"] = V1 or "no system matches a logged decoder"
    # V2: lag metric on the logged trajectories vs her per_step.csv
    V2, logged = {}, {}
    for n, Tr in T.items():
        logged[n] = [hand.lag_mm(Tr["q_before_world"][k], Tr["requested_contacts_world"][k], Tr["contact_valid"][k])
                     for k in range(len(Tr["intent"]))]
    csv_p = Path(a.traces) / "per_step.csv"
    if csv_p.exists():
        ref = {}
        for row in csv.DictReader(open(csv_p)):
            ref.setdefault(row["decoder"], {})[int(row["step"])] = float(row["contact_before_mm"])
        for n in T:
            d = [abs(logged[n][k] - ref[n][k]) for k in ref.get(n, {})]
            V2[n] = {"max_abs_diff_mm": round(max(d), 4) if d else None, "n": len(d)}
    S["V2_lag_metric_vs_per_step_csv"] = V2 or "per_step.csv not found"
    S["logged"] = {n: summarize([{"step": k, "lag_mm": round(v, 3), "requested_wrist_mm":
                                  float(np.linalg.norm(T[n]["q_target_world"][k, :3] - T[n]["q_before_world"][k, :3]) * 1000)}
                                 for k, v in enumerate(logged[n])]) for n in T}
    S["logged_lag_mm"] = {n: [round(v, 2) for v in logged[n]] for n in T}
    # the replays
    S["replay"] = {}
    for n, d in decs.items():
        rows = replay(d, T["kite"], hand, alpha)
        S["replay"][n] = {"summary": summarize(rows), "lag_mm": [r["lag_mm"] for r in rows],
                          "requested_wrist_mm": [r["requested_wrist_mm"] for r in rows]}
        print(n, json.dumps(S["replay"][n]["summary"]), flush=True)
    # V3: replay of the logged decoders vs their logged lag (window)
    V3 = {}
    for n, d in decs.items():
        trace = "kite" if n == "kite_released" else ("cf3e" if d.sha == CF3E_S0_SHA256 else None)
        if trace:
            a_, b_ = np.array(S["replay"][n]["lag_mm"][WINDOW[0]:WINDOW[1]]), np.array(logged[trace][WINDOW[0]:WINDOW[1]])
            V3[n] = {"vs_logged": trace, "mean_abs_diff_mm": round(float(np.abs(a_ - b_).mean()), 2),
                     "replay_mean_mm": round(float(a_.mean()), 2), "logged_mean_mm": round(float(b_.mean()), 2),
                     "replay_at_35_mm": round(float(a_[-1]), 2), "logged_at_35_mm": round(float(b_[-1]), 2)}
    S["V3_replay_vs_logged"] = V3
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    L = ["# Offline closed-loop replay, episode 55 (evaluation only)", "",
         f"Tracking {a.tracking}, alpha {S['_meta']['alpha']}; window steps {WINDOW[0]}-{WINDOW[1] - 1}; line {LAG_LINE_MM:g} mm.", "",
         f"Checks: V1 {json.dumps(S['V1_open_loop_reproduction'])}", f"V2 {json.dumps(S['V2_lag_metric_vs_per_step_csv'])}",
         f"V3 {json.dumps(V3)}", "", "| system | lag mean | lag max | lag @35 | steps >= 40 mm | first >= 40 | holds < 40 | req. step median |",
         "|---|---|---|---|---|---|---|---|"]
    for n, s in [(f"logged {k}", v) for k, v in S["logged"].items()] + [(k, v["summary"]) for k, v in S["replay"].items()]:
        L.append(f"| {n} | {s['lag_mean_mm']} | {s['lag_max_mm']} | {s['lag_at_step_35_mm']} | {s['steps_over_40mm']} | "
                 f"{s['first_step_over_40mm']} | {s['holds_below_40mm']} | {s['requested_wrist_mm_median']} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
